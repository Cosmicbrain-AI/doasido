"""Simulation backends for retargeting (paper Section 3.2, Appendix B).

Real retargeting runs in MuJoCo Warp (GPU-parallel, which is what makes thousands
of samples per planning step tractable) at sim_dt = 0.005 s (200 Hz). Object meshes
are convex-decomposed with CoACD and dilated by 2 mm to stabilize contact-rich
tasks. Warmup uses an object weld that is released after H steps.

This file defines the SimBackend interface, a MuJoCoWarpSim adapter, and a
MockSim that integrates a trivial linear "object follows hand" dynamics so the
MPPI optimizer and reward stack can be tested without a GPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .adapters import require


class SimBackend(Protocol):
    def reset(self, init_state) -> None: ...
    def set_object_weld(self, active: bool) -> None: ...
    def apply_object_wrench(self, force, torque) -> None: ...
    def step(self, hand_ctrl) -> dict: ...


@dataclass
class SimConfig:
    sim_dt: float = 0.005
    mesh_dilation_m: float = 0.002    # 2 mm dilation (Appendix B)
    use_coacd: bool = True            # convex decomposition for collision geometry


class MuJoCoWarpSim:
    """MuJoCo Warp adapter. Loads a hand+object model and rolls out controls on GPU."""

    def __init__(self, mjcf_path: str, cfg: SimConfig):
        self._mjwarp = require(
            "mujoco_warp",
            "pip install mujoco-warp (and a CUDA-capable GPU)",
            "build the hand+object MJCF with CoACD-decomposed, 2mm-dilated meshes",
        )
        self.cfg = cfg
        self.mjcf_path = mjcf_path
        # Model build, batched data allocation, and weld-constraint handles are
        # specific to your MJCF; wire them here.
        raise NotImplementedError(
            "Construct the MuJoCo Warp model/data and weld handle for your asset."
        )


class MockSim(SimBackend):
    """Deterministic toy sim: the object is dragged toward the hand by a spring.

    Enough structure for the optimizer to have a gradient-free signal to climb and
    for the reward/transition logic to fire, with zero external dependencies.
    """

    def __init__(self, dt: float = 0.005, stiffness: float = 8.0):
        self.dt = dt
        self.k = stiffness
        self._weld = False
        self._wrench = (np.zeros(3), np.zeros(3))
        self.obj_pos = np.zeros(3)
        self.obj_quat = np.array([1.0, 0, 0, 0])
        self.hand_pos = np.zeros(3)

    def reset(self, init_state) -> None:
        self.obj_pos = np.asarray(init_state.get("obj_pos", np.zeros(3)), dtype=float).copy()
        self.obj_quat = np.asarray(init_state.get("obj_quat", [1.0, 0, 0, 0]), dtype=float).copy()
        self.hand_pos = np.asarray(init_state.get("hand_pos", np.zeros(3)), dtype=float).copy()

    def set_object_weld(self, active: bool) -> None:
        self._weld = active

    def apply_object_wrench(self, force, torque) -> None:
        self._wrench = (np.asarray(force), np.asarray(torque))

    def step(self, hand_ctrl) -> dict:
        hand_ctrl = np.asarray(hand_ctrl, dtype=float)
        self.hand_pos = hand_ctrl[:3]
        force, _ = self._wrench
        if not self._weld:
            # spring pull toward hand plus any perturbation force
            self.obj_pos = self.obj_pos + self.dt * (self.k * (self.hand_pos - self.obj_pos) + force)
        self._wrench = (np.zeros(3), np.zeros(3))
        hand_obj_dist = float(np.linalg.norm(self.hand_pos - self.obj_pos))
        return {
            "obj_pos": self.obj_pos.copy(),
            "obj_quat": self.obj_quat.copy(),
            "hand_pos": self.hand_pos.copy(),
            "hand_obj_dist": hand_obj_dist,
            "hand_object_contact": hand_obj_dist < 0.05,
            "object_floor_contact": abs(self.obj_pos[2]) < 0.02,
            "max_penetration": 0.0,
        }
