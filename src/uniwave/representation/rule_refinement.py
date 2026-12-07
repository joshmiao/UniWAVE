"""Opt-in, fixed-sigma Gaussian refinement of the production rule decoder.

Q0 always calls ``codec.decode`` unchanged. Q1 uses the same blue-background
estimate, threshold support, gripper and codec geometry. It has no fitted state
or test-dependent parameters and never replaces the production default.
"""
from __future__ import annotations

import torch
from uniwave.representation.action_decoder_validity import geometry_validity


FALLBACK_REASONS = {0: "none", 1: "insufficient_support", 2: "nonfinite",
                    3: "ill_conditioned", 4: "outside_tile"}


def refine_gaussian_centres(signal, centres, *, sigma=3.0):
    """Fit one log-Gaussian per marker, returning FP32 centres and diagnostics.

    ``signal`` is [...,H,W], after the production background subtraction;
    ``centres`` is the corresponding Q0 [...,2] threshold centroid. WLS uses
    float64 locally scaled coordinates and exactly the Q0 20%-peak support.
    Failure is local to a marker and returns its original centre unchanged.
    """
    if sigma != 3.0:
        raise ValueError("Q1 is predeclared for renderer sigma_pixels=3 only")
    if signal.shape[:-2] != centres.shape[:-1] or centres.shape[-1] != 2:
        raise ValueError("signal and Q0 centre shapes differ")
    h, w = signal.shape[-2:]
    s = signal.double()
    c = centres.double()
    yy, xx = torch.meshgrid(torch.arange(h, device=s.device, dtype=s.dtype),
                            torch.arange(w, device=s.device, dtype=s.dtype), indexing="ij")
    dx, dy = xx-c[..., 0, None, None], yy-c[..., 1, None, None]
    peak = s.flatten(-2).amax(-1)
    support = (s >= .2*peak[..., None, None]) & (s > 1e-8)
    count = support.sum((-2, -1))
    finite = torch.isfinite(s).all((-2, -1)) & torch.isfinite(c).all(-1)
    # Invalid pixels are masked before arithmetic, not merely multiplied by zero.
    safe_s = torch.where(support & torch.isfinite(s), s, torch.ones_like(s))
    weight = torch.where(support & finite[..., None, None],
                         (safe_s/peak.clamp_min(1e-8)[..., None, None]).square(), 0)
    design = torch.stack((torch.ones_like(dx), dx/sigma, dy/sigma), -1)
    design = torch.where(torch.isfinite(design), design, 0).flatten(-3, -2)
    response = (safe_s.log() + (dx.square()+dy.square())/(2*sigma**2))
    response = torch.where(support & finite[..., None, None], response, 0).flatten(-2)
    weight = weight.flatten(-2)
    gram = torch.einsum("...ni,...n,...nj->...ij", design, weight, design)
    rhs = torch.einsum("...ni,...n,...n->...i", design, weight, response)
    system_finite = torch.isfinite(gram).all((-2, -1)) & torch.isfinite(rhs).all(-1)
    finite = finite & system_finite
    eye = torch.eye(3, device=s.device, dtype=s.dtype)
    gram = torch.where(finite[..., None, None], gram, eye)
    rhs = torch.where(finite[..., None], rhs, 0)
    eigen = torch.linalg.eigvalsh(gram)
    conditioned = (eigen[..., 0] > 1e-8*eigen[..., -1]) & (eigen[..., -1] > 0)
    eligible = finite & (count >= 6) & conditioned
    beta = torch.linalg.solve(torch.where(eligible[..., None, None], gram, eye),
                              torch.where(eligible[..., None], rhs, 0)[..., None]).squeeze(-1)
    residual = response-torch.einsum("...ni,...i->...n", design, beta)
    residual_mse = (weight*residual.square()).sum(-1)/weight.sum(-1).clamp_min(1e-300)
    fitted = c + sigma*beta[..., 1:]
    limit = fitted.new_tensor((w-1, h-1))
    fit_finite = torch.isfinite(fitted).all(-1)
    in_bounds = ((fitted >= -1e-6) & (fitted <= limit+1e-6)).all(-1)
    accepted = eligible & fit_finite & in_bounds
    # Only <=1e-6 pixel floating-point overshoot may return to an exact boundary.
    fitted = torch.minimum(fitted.clamp_min(0), limit)
    refined = torch.where(accepted[..., None], fitted, c).to(centres.dtype)
    reason = torch.zeros_like(count)
    reason = torch.where(~in_bounds, 4, reason)
    reason = torch.where(~conditioned, 3, reason)
    reason = torch.where((~finite) | (~fit_finite), 2, reason)
    reason = torch.where((count < 6) & finite, 1, reason)
    reason = torch.where(accepted, 0, reason)
    return refined, {"fallback": ~accepted, "fallback_reason": reason,
                     "support_pixels": count, "weighted_log_residual_mse": residual_mse,
                     "gram_eigenvalue_ratio": eigen[..., 0]/eigen[..., -1].clamp_min(1e-300)}


def decode_rule(codec, images, *, normalized=False, refined=False, return_diagnostics=False):
    """Decode Q0 or Q1 with the original per-arm invalid-output contract."""
    if not refined:
        return codec.decode(images, normalized=normalized, return_diagnostics=return_diagnostics)
    if codec.config.sigma_pixels != 3.0 or getattr(codec, "marker_count", 3) != 3:
        raise ValueError("Q1 requires the fixed sigma3 three-marker renderer")
    _, original = codec.decode(images, normalized=normalized, return_diagnostics=True)
    x = images.float()
    if normalized:
        x = (x+1)/2
    patches = codec.split_patches(x)
    baseline = patches[..., 2, :, :].flatten(-2).quantile(.2, dim=-1)
    grip = baseline/codec.config.gripper_background
    bg = torch.stack((torch.zeros_like(baseline), torch.zeros_like(baseline), baseline), -1)
    signal = (patches-bg[..., None, None]).clamp_min(0)
    threshold = signal.flatten(-2).amax(-1)*.2
    weight = torch.where(signal >= threshold[..., None, None], signal, 0)
    yy, xx = torch.meshgrid(torch.arange(codec.tile_height, device=x.device),
                            torch.arange(codec.tile_width, device=x.device), indexing="ij")
    denom = weight.sum((-2, -1)).clamp_min(1e-8)
    centres = torch.stack(((weight*xx).sum((-2, -1))/denom,
                           (weight*yy).sum((-2, -1))/denom), -1)
    centres, fit = refine_gaussian_centres(signal, centres)
    actions = codec.actions_from_centres(centres, grip)
    valid = original["valid_arm"] & geometry_validity(codec, centres, grip)
    diagnostics = {**original, **fit, "valid_arm": valid, "q0_valid_arm": original["valid_arm"],
                   "centres": centres, "fallback_reason_names": FALLBACK_REASONS}
    if return_diagnostics:
        return actions, diagnostics
    if not bool(valid.all()):
        raise ValueError("invalid action glyph: absent/nonfinite/degenerate markers")
    return actions
