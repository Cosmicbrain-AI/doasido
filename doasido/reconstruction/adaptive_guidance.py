"""Adaptive pose-guidance strength (paper Section 3.1, Appendix A).

The guided-diffusion tracker blends each Euler step toward the previous frame's
pose with strength alpha_p. A fixed alpha_p is brittle: too high freezes the
object so it cannot rotate, too low lets it flip. The paper derives alpha_p per
frame from the object's measured in-plane rotation, estimated from cheap 2D
point tracks.

Procedure, per consecutive frame pair:
  1. sample N points inside the object mask,
  2. track them to the next frame (BootsTAPIR adapter),
  3. keep points that stay inside the next mask,
  4. fit a 2D rigid transform by SVD -> in-plane rotation magnitude |dtheta|,
  5. set alpha_p as a clamped affine function of |dtheta|.

Default coefficients are taken verbatim from the paper:
    alpha_p(k) = max(0.1, 0.7 - 0.09 * |dtheta_k|)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..utils.se3 import umeyama_2d


@dataclass
class AdaptiveGuidanceConfig:
    num_points: int = 20            # points sampled inside the object mask
    alpha_max: float = 0.7          # intercept of the affine map
    alpha_slope: float = 0.09       # slope on |dtheta| (radians)
    alpha_floor: float = 0.1        # clamp floor
    shape_guidance: float = 0.95    # fixed alpha_s in [0.9, 1.0] for rigid objects


def alpha_p_from_rotation(dtheta: float, cfg: AdaptiveGuidanceConfig) -> float:
    """Clamped affine map from in-plane rotation magnitude to pose-guidance strength."""
    return float(max(cfg.alpha_floor, cfg.alpha_max - cfg.alpha_slope * abs(dtheta)))


def estimate_inplane_rotation(
    tracks_prev: np.ndarray,
    tracks_next: np.ndarray,
    valid: np.ndarray,
) -> float:
    """Fit a 2D rigid transform to surviving point tracks and return |dtheta| in radians.

    tracks_prev, tracks_next: (N, 2) pixel coordinates.
    valid: (N,) bool, points that remained inside the next mask.
    """
    src = tracks_prev[valid]
    dst = tracks_next[valid]
    if len(src) < 2:
        return 0.0
    angle, _ = umeyama_2d(src, dst)
    return abs(angle)


def compute_alpha_schedule(
    point_tracker,
    masks: list[np.ndarray],
    rng: np.random.Generator,
    cfg: AdaptiveGuidanceConfig,
) -> np.ndarray:
    """Compute the per-frame alpha_p schedule for a clip.

    point_tracker: object exposing track(points_xy, frame_a_idx, frame_b_idx)
                   -> (next_points_xy (N,2), valid (N,)). See adapters.point_tracks.
    masks: list of (H, W) bool object masks, one per frame.
    Returns alpha_p of shape (num_frames,); frame 0 uses alpha_max by convention.
    """
    num_frames = len(masks)
    alphas = np.full(num_frames, cfg.alpha_max, dtype=np.float64)
    for k in range(1, num_frames):
        mask_prev = masks[k - 1]
        ys, xs = np.nonzero(mask_prev)
        if len(xs) == 0:
            alphas[k] = cfg.alpha_max
            continue
        idx = rng.choice(len(xs), size=min(cfg.num_points, len(xs)), replace=False)
        pts = np.stack([xs[idx], ys[idx]], axis=1).astype(np.float64)
        nxt, valid = point_tracker.track(pts, k - 1, k)
        dtheta = estimate_inplane_rotation(pts, nxt, valid)
        alphas[k] = alpha_p_from_rotation(dtheta, cfg)
    return alphas
