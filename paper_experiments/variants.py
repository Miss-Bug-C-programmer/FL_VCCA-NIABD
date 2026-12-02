from __future__ import annotations
import os
import torch

VCAA_MODES = {'full','current-only','uniform','freshness-only','content-only'}
NIABD_MODES = {'full','historical-only-purification','consensus-only-purification','unprotected-memory'}

def vcaa_mode():
    mode = os.environ.get('PAPER_VCAA_MODE','full')
    if mode not in VCAA_MODES: raise ValueError(f'Unknown VCAA mode: {mode}')
    return mode

def niabd_mode():
    mode = os.environ.get('PAPER_NIABD_MODE','full')
    if mode not in NIABD_MODES: raise ValueError(f'Unknown NIABD mode: {mode}')
    return mode

def vcaa_policy(mode, version, valid, reason, raw_weight, reliability, factor, config):
    """Never override the shared hard gate. Called only for hard-valid rows."""
    if mode == 'full': return valid, reason, raw_weight, None
    if mode == 'current-only':
        valid = int(version['version_lag']) == 0
        return valid, '' if valid else 'current_only_lag', 1.0 if valid else 0.0, mode
    if mode == 'uniform': return True, '', 1.0, mode
    if mode == 'freshness-only': return True, '', float(version['freshness_score']), mode
    if mode == 'content-only':
        weight = (float(config.version_weight)+(1-float(config.version_weight))*float(reliability))*float(factor)
        return valid, reason, weight if valid else 0.0, mode
    raise ValueError(mode)

def update_unprotected_memory(controller, stacked):
    """All-reference robust EMA; no eligibility, phase freeze, clipping, or recovery mask.
    Keep initialization and threshold policy unchanged. Use same NORMAL/RECOVERY LR;
    SUSPICIOUS uses NORMAL LR rather than freezing. This is a joint memory-protection ablation.
    """
    c = controller
    center, var = c._robust_center_variance(stacked)
    eta = float(c.config.recovery_memory_lr if c._phase == c.RECOVERY else c.config.effective_normal_memory_lr)
    if not 0 < eta <= 1: raise ValueError('Unprotected-memory EMA requires positive update rate <=1')
    new_mean = (1-eta)*c._trusted_mean + eta*center
    new_var = (1-eta)*c._trusted_variance + eta*var.clamp_min(float(c.config.minimum_standard_deviation)**2)
    if not torch.isfinite(new_mean).all() or not torch.isfinite(new_var).all(): raise ValueError('Nonfinite memory')
    c._set_memory(new_mean, new_var)
    n = int(stacked.shape[0])*int(stacked.shape[1])
    c._observation_count += n
    c._eligible_teacher_observations += n
    c._memory_update_rounds += 1
    return True
