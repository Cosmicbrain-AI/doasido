"""Core data types passed between pipeline stages.

The whole system is a function:

    RGB video  ->  HandObjectTrajectory  ->  RobotTrajectory  ->  real-world rollout
                   (reconstruction)          (retargeting)        (deployment)

Keeping the interfaces small and explicit is what lets the heavy foundation
models live behind swappable adapters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class Pose:
    """A rigid 6-DoF pose: translation t (3,) and unit quaternion q (4,) as (w, x, y, z)."""

    t: np.ndarray
    q: np.ndarray

    def __post_init__(self) -> None:
        self.t = np.asarray(self.t, dtype=np.float64).reshape(3)
        self.q = np.asarray(self.q, dtype=np.float64).reshape(4)
        n = np.linalg.norm(self.q)
        if n > 0:
            self.q = self.q / n


@dataclass
class FrameReconstruction:
    """Per-frame output of the reconstruction stage."""

    frame_index: int
    hand_vertices: Optional[np.ndarray] = None        # (V, 3) HaWoR mesh, near-metric
    hand_joints: Optional[np.ndarray] = None          # (J, 3) 21 MANO joints
    object_pose: Optional[Pose] = None                # object pose in camera/world frame
    object_mask: Optional[np.ndarray] = None          # (H, W) bool
    hand_mask: Optional[np.ndarray] = None            # (H, W) bool
    depth: Optional[np.ndarray] = None                # (H, W) metric depth from MoGe
    intrinsics: Optional[np.ndarray] = None           # (3, 3) camera matrix


@dataclass
class HandObjectTrajectory:
    """The metric 4D hand-object trajectory: the reconstruction-stage deliverable."""

    object_mesh: np.ndarray                           # (V, 3) canonical object vertices (fixed shape)
    object_faces: np.ndarray                          # (F, 3) int
    frames: list[FrameReconstruction] = field(default_factory=list)
    fps: float = 30.0
    gravity_aligned: bool = False

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    def object_poses(self) -> list[Pose]:
        return [f.object_pose for f in self.frames]


@dataclass
class RobotTrajectory:
    """The retargeting-stage deliverable: controls playable in simulation and on hardware."""

    hand_joint_targets: np.ndarray                    # (T, n_hand_dof)
    object_poses: np.ndarray                          # (T, 7) achieved object pose (t, q) in sim
    success: bool = False
    pos_error: float = float("nan")                   # mean object position error (m)
    rot_error: float = float("nan")                   # mean object rotation error (rad)
    arm_joint_targets: Optional[np.ndarray] = None    # (T, n_arm_dof) filled at deployment
    control_hz: float = 50.0
