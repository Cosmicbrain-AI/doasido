"""Annealed sampling-based optimizer (paper Section 3.2, builds on SPIDER [15]).

MPPI-style optimization with a kernel annealed across both iterations and the
prediction horizon, shifting from broad exploration to local refinement. This
module owns the optimizer logic only; rolling out controls in physics is the
sim adapter's job, injected as `rollout_fn`.

Per planning step (Table 4 defaults):
  evaluate num_samples = 1024 control sequences,
  for max_iterations = 32 iterations,
  control knots every knot_dt = 0.2 s over a horizon = 3.0 s,
  noise scale annealed from first_ctrl_noise_scale (1.0) to last/final.

Reference blending (Appendix B): initial samples are centered on the previous
plan's controls with the next reference chunk appended; we interpolate the seam
to avoid jerky transitions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class MPPIConfig:
    num_samples: int = 1024
    max_iterations: int = 32
    horizon: float = 3.0
    ctrl_dt: float = 0.5              # planning/control period (2 Hz planning)
    knot_dt: float = 0.2             # spline knot spacing
    sim_dt: float = 0.005            # 200 Hz sim
    first_ctrl_noise_scale: float = 1.0
    last_ctrl_noise_scale: float = 4.0
    final_noise_scale: float = 0.01
    pos_noise_scale: float = 0.01
    rot_noise_scale: float = 0.01
    joint_noise_scale: float = 0.1
    temperature: float = 1.0         # MPPI softmax temperature
    plan_period: float = 0.5         # replan every 0.5 s (2 Hz)


def _annealed_noise(iteration: int, horizon_frac: np.ndarray, cfg: MPPIConfig) -> np.ndarray:
    """Noise std per knot, annealed over iterations and across the horizon.

    Iterations: linearly decay overall scale toward final_noise_scale.
    Horizon: interpolate first_ctrl_noise_scale -> last_ctrl_noise_scale across the
    horizon so the far end of the plan is explored more aggressively.
    """
    iter_frac = iteration / max(1, cfg.max_iterations - 1)
    overall = (1 - iter_frac) * 1.0 + iter_frac * cfg.final_noise_scale
    across = cfg.first_ctrl_noise_scale + horizon_frac * (
        cfg.last_ctrl_noise_scale - cfg.first_ctrl_noise_scale
    )
    return overall * across


def mppi_plan(
    mean_controls: np.ndarray,        # (K, ctrl_dim) current knot means
    rollout_fn: Callable[[np.ndarray], float],  # control_seq (K, ctrl_dim) -> return
    cfg: MPPIConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Optimize a control knot sequence with annealed MPPI. Returns refined means."""
    K, ctrl_dim = mean_controls.shape
    horizon_frac = np.linspace(0.0, 1.0, K)[:, None]
    mean = mean_controls.copy()

    for it in range(cfg.max_iterations):
        std = _annealed_noise(it, horizon_frac, cfg)               # (K, 1)
        noise = rng.standard_normal((cfg.num_samples, K, ctrl_dim)) * std[None]
        samples = mean[None] + noise                              # (S, K, ctrl_dim)

        returns = np.array([rollout_fn(samples[s]) for s in range(cfg.num_samples)])

        # MPPI softmax weighting over returns
        adv = returns - returns.max()
        weights = np.exp(adv / max(cfg.temperature, 1e-6))
        weights /= weights.sum() + 1e-12
        mean = np.einsum("s,skc->kc", weights, samples)
    return mean


def blend_reference_seam(prev_controls: np.ndarray, next_reference: np.ndarray,
                         blend_steps: int = 4) -> np.ndarray:
    """Interpolate the seam between previously optimized controls and the next
    reference chunk (Appendix B reference blending) to avoid jerky transitions."""
    if blend_steps <= 0 or len(prev_controls) == 0:
        return next_reference
    seam = min(blend_steps, len(next_reference), len(prev_controls))
    out = next_reference.copy()
    w = np.linspace(0.0, 1.0, seam)[:, None]
    out[:seam] = (1 - w) * prev_controls[-seam:] + w * next_reference[:seam]
    return out
