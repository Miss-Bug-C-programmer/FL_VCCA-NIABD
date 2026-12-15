"""Server-side constrained contribution optimization (no new dependencies).

Minimize proxy mixture NLL + lambda_D * weighted JSD + lambda_F * KL(alpha||pi)
on the simplex with an optional weighted source-round lag budget. Computations
use float64; an entropy-proximal mirror step preserves feasibility, and a
convex lower-bound certificate checks the final objective gap.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
import numpy as np

OPT_MODES = ("legacy", "opt", "opt-budget")
OPT_ALGORITHM_VERSION = "vcaa-v10-staleness-constrained-contribution"

# These columns are shared by the controller, runtime and runner CSV exporter.
OPT_ROUND_FIELDS = (
    "vcaa_opt_mode", "vcaa_opt_status", "vcaa_opt_converged",
    "vcaa_opt_iterations", "vcaa_opt_time_s", "vcaa_opt_objective",
    "vcaa_opt_initial_objective", "vcaa_opt_gap", "vcaa_opt_proxy_nll",
    "vcaa_opt_prior_proxy_nll", "vcaa_opt_legacy_proxy_nll",
    "vcaa_opt_weighted_jsd", "vcaa_opt_legacy_weighted_jsd", "vcaa_opt_kl_prior",
    "vcaa_opt_budget_requested", "vcaa_opt_budget_effective",
    "vcaa_opt_budget_relaxed", "vcaa_opt_budget_active",
    "vcaa_opt_budget_violation", "vcaa_opt_weighted_lag",
    "vcaa_opt_stale_mass", "vcaa_opt_prior_stale_mass", "vcaa_opt_legacy_stale_mass",
    "vcaa_opt_positive_teachers", "vcaa_opt_probability_floor_count",
)
OPT_TEACHER_FIELDS = ("vcaa_opt_prior_weight", "vcaa_opt_legacy_weight", "vcaa_opt_mode")


@dataclass(frozen=True)
class ContributionSolution:
    weights: np.ndarray
    prior: np.ndarray
    diagnostics: dict


def _softmax(logits: np.ndarray) -> np.ndarray:
    exps = np.exp(logits - np.max(logits))
    return exps / exps.sum()


def _logsumexp(logits: np.ndarray) -> float:
    m = float(np.max(logits))
    return m + math.log(float(np.exp(logits - m).sum()))


def _project_log(logq: np.ndarray, lags: np.ndarray, budget: float) -> np.ndarray:
    """I-projection onto simplex and lag budget, using exponential tilting."""
    q = _softmax(logq)
    if float(q @ lags) <= budget:
        return q
    levels = np.unique(lags)
    if budget <= levels[0]:
        mask = lags == levels[0]
        result = np.zeros_like(q)
        result[mask] = _softmax(logq[mask])
        return result
    if len(levels) == 2:
        # Exact solution for the paper's default lag in {0,1}; avoids
        # numerical cancellation even for very different group log masses.
        high_mass = (budget - levels[0]) / (levels[1] - levels[0])
        result = np.zeros_like(q)
        for level, mass in ((levels[0], 1.0 - high_mass), (levels[1], high_mass)):
            mask = lags == level
            result[mask] = mass * _softmax(logq[mask])
        return result
    # General max-version-lag: group by lag and search the dual multiplier.
    group_logits = np.array([_logsumexp(logq[lags == v]) for v in levels])
    shifted = levels - levels[0]
    lo, hi = 0.0, 1.0
    while float(_softmax(group_logits - hi * shifted) @ levels) > budget:
        hi *= 2.0
        if not math.isfinite(hi):
            raise RuntimeError("Cannot bracket the lag-budget projection.")
    for _ in range(100):
        mid = lo + (hi - lo) / 2.0
        if float(_softmax(group_logits - mid * shifted) @ levels) > budget:
            lo = mid
        else:
            hi = mid
    masses = _softmax(group_logits - hi * shifted)
    result = np.zeros_like(q)
    for level, mass in zip(levels, masses):
        mask = lags == level
        result[mask] = mass * _softmax(logq[mask])
    return result


def _kl(x: np.ndarray, logprior: np.ndarray) -> float:
    positive = x > 0
    return float(x[positive] @ (np.log(x[positive]) - logprior[positive]))


def _linear_oracle(grad: np.ndarray, lags: np.ndarray, budget: float) -> np.ndarray:
    """Exact LP oracle for the no-KL ablation (vertices have <=2 nonzeros)."""
    best = math.inf
    ans = np.zeros_like(grad)
    for i in np.flatnonzero(lags <= budget):
        if grad[i] < best:
            best = float(grad[i]); ans[:] = 0; ans[i] = 1
        for j in np.flatnonzero(lags > budget):
            mass = (budget - lags[i]) / (lags[j] - lags[i])
            val = (1 - mass) * grad[i] + mass * grad[j]
            if val < best:
                best = float(val); ans[:] = 0; ans[i] = 1 - mass; ans[j] = mass
    return ans


def solve_contributions(
    true_probs: np.ndarray, jsd: np.ndarray, freshness: np.ndarray,
    lags: np.ndarray, *, legacy_weights: np.ndarray | None = None,
    mode: str = "opt-budget", lambda_d: float = 0.25, lambda_f: float = 0.1,
    proxy_weight: float = 1.0, budget: float = 0.25,
    max_iter: int = 1000, tol: float = 1e-7,
) -> ContributionSolution:
    """Optimize on the admitted set; budget relaxes only to min observed lag.

    true_probs[i,p] = softmax(Z_i/T)[p,y_p]. An explicit 1e-12 floor is
    applied to the per-teacher true-class probability for numeric stability;
    it is inactive for typical logits and counted in diagnostics. For KL=0,
    use deterministic Frank-Wolfe with line search (may need more iterations).
    Non-convergence is an error, not a silent fallback to legacy weighting.
    """
    started = time.perf_counter()
    a = np.asarray(true_probs, dtype=np.float64)
    d = np.asarray(jsd, dtype=np.float64)
    f = np.asarray(freshness, dtype=np.float64)
    lag = np.asarray(lags, dtype=np.float64)
    n = len(f)
    if mode not in ("opt", "opt-budget") or a.ndim != 2 or a.shape[0] != n or not n or not a.shape[1]:
        raise ValueError("Invalid contribution optimization dimensions/mode.")
    if d.shape != (n,) or lag.shape != (n,) or f.shape != (n,):
        raise ValueError("Contribution vectors must match the action set.")
    if not all(np.isfinite(v).all() for v in (a,d,f,lag)) or np.any(a < 0) or np.any(a > 1) or np.any(f < 0) or np.any(lag < 0) or np.any(lag != np.floor(lag)):
        raise ValueError("Invalid contribution optimization inputs.")
    if not all(math.isfinite(v) and v >= 0 for v in (lambda_d,lambda_f,proxy_weight,budget)) or not math.isfinite(tol) or tol <= 0 or max_iter < 1:
        raise ValueError("Invalid contribution optimization hyperparameters.")
    floor_count = int(np.count_nonzero(a < 1e-12))
    a = np.maximum(a, 1e-12)
    d = np.maximum(d, 0.0)  # JSD can have tiny negative float roundoff.
    f = np.maximum(f, np.finfo(np.float64).tiny)
    prior = f / f.sum()
    logprior = np.log(prior)
    legacy = prior if legacy_weights is None else np.asarray(legacy_weights, dtype=np.float64)
    if legacy.shape != (n,) or not np.isfinite(legacy).all() or np.any(legacy < 0) or legacy.sum() <= 0:
        raise ValueError("Invalid legacy diagnostic weights.")
    legacy = legacy / legacy.sum()
    requested = float(budget) if mode == "opt-budget" else math.nan
    effective = max(float(budget), float(lag.min())) if mode == "opt-budget" else float(lag.max())
    relaxed = mode == "opt-budget" and effective > requested
    # Remove forced-zero coordinates from the solver, not from the action set.
    support = lag <= effective if effective == float(lag.min()) else np.ones(n, dtype=bool)
    aa, dd, ll, lp = a[support], d[support], lag[support], logprior[support]
    x = _project_log(lp, ll, effective)

    def smooth(w):
        g = np.einsum("i,ip->p", w, aa)
        return float(-proxy_weight * np.log(g).mean() + lambda_d * (w @ dd))

    def grad(w):
        return -proxy_weight * (np.einsum("ip,p->i", aa, 1.0 / np.einsum("i,ip->p", w, aa))) / aa.shape[1] + lambda_d * dd

    def obj(w):
        return smooth(w) + lambda_f * _kl(w, lp)

    initial = obj(x)
    step = 1.0
    gap = math.inf
    for iteration in range(max_iter + 1):
        g = grad(x)
        # Linearize only the smooth part: its first-order lower bound plus
        # exact minimization of the entropy term gives a global certificate.
        if lambda_f > 0:
            oracle = _project_log(lp - g / lambda_f, ll, effective)
        else:
            oracle = _linear_oracle(g, ll, effective)
        gap = max(0.0, float(g @ (x - oracle)) + lambda_f * (_kl(x, lp) - _kl(oracle, lp)))
        if gap <= tol:
            break
        if iteration == max_iter:
            raise RuntimeError(f"VCAA contribution solver did not converge: gap={gap:.6g}, tol={tol:.6g}, iterations={max_iter}.")
        if lambda_f == 0:
            # Convex one-dimensional exact line search by derivative bisection.
            direction = oracle - x
            if float(grad(oracle) @ direction) <= 0:
                x = oracle
            else:
                lo, hi = 0.0, 1.0
                for _ in range(45):
                    t = (lo + hi) / 2
                    if float(grad(x + t * direction) @ direction) < 0:
                        lo = t
                    else:
                        hi = t
                x = x + ((lo + hi) / 2) * direction
            continue
        # Composite mirror descent with exact KL proximal projection. Increase
        # trial step after successful iterations; backtrack by Bregman bound.
        step = min(step * 1.5, 1e6)
        old_smooth = smooth(x)
        logx = np.log(np.maximum(x, 1e-300))
        for _ in range(80):
            logq = (logx + step * (lambda_f * lp - g)) / (1 + step * lambda_f)
            y = _project_log(logq, ll, effective)
            if smooth(y) <= old_smooth + float(g @ (y - x)) + _kl(y, logx) / step + 1e-13 and obj(y) <= obj(x) + 1e-12:
                x = y
                break
            step *= 0.5
        else:
            raise RuntimeError("VCAA contribution line search failed.")
    weights = np.zeros(n, dtype=np.float64)
    weights[support] = x
    weighted_lag = float(weights @ lag)
    violation = max(0.0, weighted_lag - effective) if mode == "opt-budget" else 0.0
    if not np.isfinite(weights).all() or np.any(weights < 0) or abs(weights.sum() - 1) > 1e-9 or violation > 1e-9:
        raise RuntimeError("VCAA contribution solution is infeasible.")
    diag = {
        "vcaa_opt_mode": mode, "vcaa_opt_status": "converged", "vcaa_opt_converged": True,
        "vcaa_opt_iterations": iteration, "vcaa_opt_time_s": time.perf_counter()-started,
        "vcaa_opt_objective": obj(x), "vcaa_opt_initial_objective": initial,
        "vcaa_opt_gap": gap, "vcaa_opt_proxy_nll": float(-np.log(np.einsum("i,ip->p", weights, a)).mean()),
        "vcaa_opt_prior_proxy_nll": float(-np.log(np.einsum("i,ip->p", prior, a)).mean()),
        "vcaa_opt_legacy_proxy_nll": float(-np.log(np.einsum("i,ip->p", legacy, a)).mean()),
        "vcaa_opt_weighted_jsd": float(weights @ d), "vcaa_opt_legacy_weighted_jsd": float(legacy @ d),
        "vcaa_opt_kl_prior": _kl(weights, logprior), "vcaa_opt_budget_requested": requested,
        "vcaa_opt_budget_effective": effective if mode == "opt-budget" else math.nan,
        "vcaa_opt_budget_relaxed": bool(relaxed),
        "vcaa_opt_budget_active": bool(mode == "opt-budget" and lag.min() < lag.max() and abs(weighted_lag-effective) <= 1e-7),
        "vcaa_opt_budget_violation": violation, "vcaa_opt_weighted_lag": weighted_lag,
        "vcaa_opt_stale_mass": float(weights[lag > 0].sum()), "vcaa_opt_prior_stale_mass": float(prior[lag > 0].sum()),
        "vcaa_opt_legacy_stale_mass": float(legacy[lag > 0].sum()), "vcaa_opt_positive_teachers": int(np.count_nonzero(weights)),
        "vcaa_opt_probability_floor_count": floor_count,
    }
    return ContributionSolution(weights, prior, diag)
