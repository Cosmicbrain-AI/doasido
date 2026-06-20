"""Guided-diffusion object tracking (paper Section 3.1, Eq. 1).

This is the heart of the paper. SAM 3D is a single-image flow-matching model
over the joint distribution p(x_s, x_p | image, mask). Run independently per
frame it gives a different mesh and an incoherent pose sequence.

Key idea: shape and pose share one latent space, so we can fix the shape at an
anchor frame and obtain a temporally coherent pose at inference time by biasing
the sampler toward the previous frame's pose.

We exploit flow-matching directly. A sample integrates the ODE
    x_dot = v_theta(x_t, t, c)
from x_0 ~ N(0, I) along the linear path x_t = (1 - t) x_0 + t x_1. At each Euler
step we take the model's free update and blend it toward a target interpolant
(Eq. 1):

    x_t^s = (1 - a_s)(x_{t-d}^s + d * v_s) + a_s * z_ref^s(t)      # shape block
    x_t^p = (1 - a_p)(x_{t-d}^p + d * v_p) + a_p * z_ref^p(t)      # pose  block

with target interpolants
    z_ref^s(t) = (1 - t) eps_s + t * x_bar_s        (toward the fixed anchor shape)
    z_ref^p(t) = (1 - t) eps_p + t * x_prev_pose    (toward the previous frame pose)

a_s is a fixed rigid-object constant in [0.9, 1.0]; a_p is the adaptive,
per-frame value from adaptive_guidance.

The SAM3D backbone (velocity field v_theta, latent encode/decode) is injected as
`backbone`; see adapters.sam3d. This module owns only the guidance logic so it
is fully testable against a mock velocity field.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..types import Pose


class FlowBackbone(Protocol):
    """Minimal interface the tracker needs from a SAM3D-style flow model."""

    pose_dim: int

    def encode_condition(self, image: np.ndarray, mask: np.ndarray): ...

    def velocity(self, x_shape, x_pose, t: float, condition):
        """Return (v_shape, v_pose), the flow velocity at (x, t, c)."""
        ...

    def decode_pose(self, x_pose) -> Pose:
        """Map a pose-latent to an SE(3) Pose."""
        ...

    def render_mask(self, pose: Pose, shape_latent, condition) -> np.ndarray:
        """Render the object silhouette for IoU-based candidate selection."""
        ...


@dataclass
class TrackerConfig:
    num_euler_steps: int = 25       # T, ODE integration steps
    num_candidates: int = 25        # N, per-frame stochastic candidates
    shape_guidance: float = 0.95    # a_s, fixed for rigid objects


def _guided_step(x, v, dt, t_next, eps, target, alpha):
    """One blended Euler step (one block of Eq. 1).

    free update:   x + dt * v
    interpolant:   z_ref(t) = (1 - t) * eps + t * target
    blended:       (1 - alpha) * free + alpha * z_ref
    """
    free = x + dt * v
    z_ref = (1.0 - t_next) * eps + t_next * target
    return (1.0 - alpha) * free + alpha * z_ref


def sample_pose_candidate(
    backbone: FlowBackbone,
    condition,
    shape_anchor,          # x_bar_s, fixed shape latent
    prev_pose_latent,      # x_prev pose latent, the pose target interpolant
    alpha_p: float,
    cfg: TrackerConfig,
    rng: np.random.Generator,
):
    """Draw one guided pose sample for a frame by integrating the blended ODE.

    Shape is also lightly guided toward the anchor (a_s) so the joint sampler
    stays on the rigid-object manifold, but only the pose block is returned and
    used downstream; shape is held fixed by construction.
    """
    eps_s = rng.standard_normal(np.shape(shape_anchor))
    eps_p = rng.standard_normal(np.shape(prev_pose_latent))
    x_s = eps_s.copy()
    x_p = eps_p.copy()

    dt = 1.0 / cfg.num_euler_steps
    for step in range(cfg.num_euler_steps):
        t_next = (step + 1) * dt
        v_s, v_p = backbone.velocity(x_s, x_p, step * dt, condition)
        x_s = _guided_step(x_s, v_s, dt, t_next, eps_s, shape_anchor, cfg.shape_guidance)
        x_p = _guided_step(x_p, v_p, dt, t_next, eps_p, prev_pose_latent, alpha_p)
    return x_p


def track_frame(
    backbone: FlowBackbone,
    image: np.ndarray,
    mask: np.ndarray,
    shape_anchor,
    prev_pose_latent,
    alpha_p: float,
    cfg: TrackerConfig,
    rng: np.random.Generator,
    selector,
):
    """Track the object in one frame.

    Draws N guided candidates, renders each silhouette, and delegates the final
    pick to `selector` (the SE(3)-clustering selector in pose_selection).
    Returns (chosen_pose, chosen_pose_latent).
    """
    condition = backbone.encode_condition(image, mask)
    cand_latents = [
        sample_pose_candidate(backbone, condition, shape_anchor, prev_pose_latent, alpha_p, cfg, rng)
        for _ in range(cfg.num_candidates)
    ]
    cand_poses = [backbone.decode_pose(z) for z in cand_latents]
    cand_masks = np.stack([backbone.render_mask(p, shape_anchor, condition) for p in cand_poses])
    chosen_pose, chosen_idx = selector(cand_poses, cand_masks, mask)
    return chosen_pose, cand_latents[chosen_idx]
