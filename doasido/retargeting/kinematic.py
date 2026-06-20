"""Kinematic retargeting reference (paper Section 3.2, Appendix B).

Before dynamics-aware optimization we compute a reference by kinematically
retargeting the human hand onto the robot hand: match fingertip positions with
inverse kinematics (mink), ignoring forces and contacts.

Robust kinematic retargeting (Appendix B): the dynamics optimizer samples around
this reference, so a bad reference dooms it. Because kinematic IK is cheap, we run
it from several random initial poses and keep the best fit, avoiding IK local
minima.

The mink solve is isolated in `_solve_ik`; supply a mink-backed solver for real
robots or the analytic mock solver for testing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class KinematicConfig:
    num_random_inits: int = 8         # multi-init for robustness
    fingertip_weight: float = 1.0
    seed: int = 0


def retarget_clip(
    human_fingertips: np.ndarray,     # (T, n_tips, 3) human fingertip targets per frame
    solver: Callable,                 # solver(targets (n_tips,3), q_init) -> (q, residual)
    n_dof: int,
    cfg: KinematicConfig,
) -> np.ndarray:
    """Kinematically retarget a whole clip. Returns (T, n_dof) joint reference.

    Each frame is warm-started from the previous frame's solution; the first frame
    uses multi-init to escape local minima.
    """
    rng = np.random.default_rng(cfg.seed)
    T = human_fingertips.shape[0]
    out = np.zeros((T, n_dof))

    # frame 0: multi-init
    best_q, best_res = None, np.inf
    for _ in range(cfg.num_random_inits):
        q_init = rng.uniform(-1.0, 1.0, size=n_dof)
        q, res = solver(human_fingertips[0], q_init)
        if res < best_res:
            best_q, best_res = q, res
    out[0] = best_q

    # subsequent frames: warm-start from previous solution
    for t in range(1, T):
        q, _ = solver(human_fingertips[t], out[t - 1])
        out[t] = q
    return out


class MinkFingertipSolver:
    """mink-backed fingertip IK solver for a real robot hand model."""

    def __init__(self, mjcf_path: str, fingertip_sites: list[str]):
        from .adapters import require  # local import to keep core import-light
        self._mink = require("mink", "pip install mink")
        self._mujoco = require("mujoco", "pip install mujoco")
        self.model = self._mujoco.MjModel.from_xml_path(mjcf_path)
        self.data = self._mujoco.MjData(self.model)
        self.sites = fingertip_sites

    def __call__(self, targets: np.ndarray, q_init: np.ndarray):
        raise NotImplementedError(
            "Wire mink tasks (FrameTask per fingertip site) and solve_ik here for "
            "your specific hand MJCF. See mink examples for the task/solve loop."
        )
