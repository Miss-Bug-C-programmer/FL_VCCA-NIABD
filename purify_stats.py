"""Matched endpoint and snapshot summaries. The independent unit is a seed."""

from __future__ import annotations

import csv
from itertools import product
from math import comb, isfinite
from pathlib import Path
from statistics import fmean, stdev
from typing import Iterable, Mapping, Sequence


def _int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError(f"Expected an integer, got {value!r}")
    return int(value)


def _validated(rows, attacks, seeds, rounds, methods):
    expected = set(product(attacks, seeds, rounds, methods))
    scores, matches = {}, {}
    for i, row in enumerate(rows):
        try:
            key = row["attack"], _int(row["seed"]), _int(row["round"]), row["method"]
            ta_n, aa_n = _int(row["ta_n"]), _int(row["aa_n"])
            plan = row["plan_id"]
            ta, aa = float(row["ta"]), float(row["aa"])
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"Malformed evaluation row {i}: {exc}") from exc
        if key in scores or key not in expected:
            raise ValueError(f"Duplicate or unexpected evaluation: {key}")
        if not (0 <= aa <= 1 and 0 <= ta <= 1 and 0 < aa_n <= ta_n):
            raise ValueError(f"Invalid score or denominator: {key}")
        if not isinstance(plan, str) or not plan.strip():
            raise ValueError(f"Empty attack plan ID: {key}")
        signature = (plan, ta_n, aa_n)
        if matches.setdefault(key[:2], signature) != signature:
            raise ValueError(f"Unmatched plan or test denominators: {key}")
        scores[key] = (100 * aa, 100 * ta)
    missing = expected.difference(scores)
    if missing:
        raise ValueError(f"Missing {len(missing)} evaluations, including {min(missing)}")
    return scores


def _summary(values: list[float], metric: str, unit: str) -> dict:
    return {
        f"{metric}_mean_{unit}": fmean(values),
        f"{metric}_sd_{unit}": stdev(values) if len(values) > 1 else "",
    }


def _paired(aa: list[float], ta: list[float], margin: float) -> dict:
    wins = sum(x > 0 for x in aa)
    losses = sum(x < 0 for x in aa)
    n = wins + losses
    tail = sum(comb(n, k) for k in range(min(wins, losses) + 1))
    p = min(1.0, 2 * tail / (2 ** n)) if n else ""
    mean_aa = round(fmean(aa), 12)
    if mean_aa > 0:
        verdict = ("lower_aa_ta_within_margin" if round(fmean(ta), 12) >= -margin
                   else "lower_aa_ta_below_margin")
    else:
        verdict = "higher_aa" if mean_aa < 0 else "equal_aa"
    return {
        **_summary(aa, "delta_aa", "pp"),
        **_summary(ta, "delta_ta", "pp"),
        "aa_wins": wins, "aa_ties": len(aa) - n, "aa_losses": losses,
        "aa_sign_p_two_sided": p, "ta_margin_pp": margin, "verdict": verdict,
    }


def summarize(
    rows: Iterable[Mapping[str, object]], *,
    attacks: Sequence[str], seeds: Sequence[int], rounds: Sequence[int],
    methods: Sequence[str], outdir: str | Path, ta_margin_pp: float = 1.0,
) -> dict[str, Path]:
    """Read fractions and report percent scores and paired percentage points.

    Positive differences favor FedKIND for both AA (other minus FedKIND) and
    TA (FedKIND minus other). Verdict applies to means only. Exact two-sided
    AA sign tests omit ties and are exploratory, without multiplicity adjustment.
    Blank SD or p denotes insufficient seeds or no nonzero pairs, respectively.
    """
    for axis in (attacks, seeds, rounds, methods):
        if not axis or len(axis) != len(set(axis)):
            raise ValueError("Each experiment axis must be nonempty and unique")
    if "FedKIND" not in methods or len(methods) < 2 or "MACRO" in attacks:
        raise ValueError("Require FedKIND and comparators. MACRO is a reserved label")
    if not isfinite(ta_margin_pp) or ta_margin_pp < 0:
        raise ValueError("TA margin must be finite and nonnegative")
    scores = _validated(rows, attacks, seeds, rounds, methods)
    window = tuple(range(21, 51))
    periods = {}
    if set(window).issubset(rounds):
        periods["R21-50"] = window
    for r in rounds:
        if "R21-50" not in periods or r not in window[:-1]:
            periods[f"R{r}"] = (r,)

    outputs = {"method_summary": [], "paired_summary": [], "paired_by_seed": []}
    groups = [(a, [a]) for a in attacks] + [("MACRO", attacks)]
    for period, selection in periods.items():
        for attack, group in groups:
            meta = {"attack": attack, "period": period}
            common = {**meta, "n_seeds": len(seeds)}
            averages = {}
            for method in methods:
                # Equal weight per round within an attack and per attack within a seed.
                for seed in seeds:
                    pairs = [scores[a, seed, r, method] for a, r in product(group, selection)]
                    averages[method, seed] = tuple(map(fmean, zip(*pairs)))
                aa, ta = zip(*(averages[method, seed] for seed in seeds))
                outputs["method_summary"].append({
                    **common, "method": method, **_summary(list(aa), "aa", "pct"),
                    **_summary(list(ta), "ta", "pct"),
                })
            for method in methods:
                if method == "FedKIND":
                    continue
                delta_aa, delta_ta = [], []
                for seed in seeds:
                    other_aa, other_ta = averages[method, seed]
                    full_aa, full_ta = averages["FedKIND", seed]
                    delta_aa.append(round(other_aa - full_aa, 12))
                    delta_ta.append(round(full_ta - other_ta, 12))
                    outputs["paired_by_seed"].append({
                        **meta, "comparator": method, "seed": seed,
                        "other_aa_pct": other_aa, "fedkind_aa_pct": full_aa,
                        "other_ta_pct": other_ta, "fedkind_ta_pct": full_ta,
                        "delta_aa_pp": delta_aa[-1], "delta_ta_pp": delta_ta[-1],
                    })
                outputs["paired_summary"].append({
                    **common, "comparator": method,
                    **_paired(delta_aa, delta_ta, ta_margin_pp),
                })

    Path(outdir).mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, table in outputs.items():
        paths[name] = Path(outdir) / f"{name}.csv"
        with paths[name].open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    return paths
