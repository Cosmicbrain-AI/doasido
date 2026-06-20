"""Deployment (paper Section 4.4, Appendix D).

The retargeted hand trajectory is not directly executable on hardware. We:
  1. map it onto the full arm+hand setup (UR3e arms + Sharpa Wave hands) via IK (mink),
  2. replay it in a MuJoCo digital twin (visualized with Viser) to catch
     self-collisions and table contacts before touching hardware,
  3. manually align the initial pose (x, y, z, yaw) to the robot workspace, since
     the reconstruction lives in the video's camera frame,
  4. roll out on hardware at roughly half speed, arms and hands commanded at 50 Hz.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..retargeting.adapters import require
from ..types import RobotTrajectory


@dataclass
class DeploymentConfig:
    control_hz: float = 50.0
    playback_speed: float = 0.5       # roughly half speed on hardware
    n_arm_dof: int = 6                # UR3e
    initial_pose_xyzyaw: tuple = (0.0, 0.0, 0.0, 0.0)  # manual workspace alignment


class ArmHandIK:
    """mink IK mapping object-relative hand targets to arm + hand joint commands."""

    def __init__(self, mjcf_path: str):
        self._mink = require("mink", "pip install mink")
        self._mujoco = require("mujoco", "pip install mujoco")
        self.model = self._mujoco.MjModel.from_xml_path(mjcf_path)

    def solve(self, traj: RobotTrajectory, cfg: DeploymentConfig) -> RobotTrajectory:
        raise NotImplementedError(
            "Set a mink end-effector FrameTask per arm + finger joint targets and "
            "solve per timestep for your UR3e + Sharpa Wave MJCF."
        )


class DigitalTwin:
    """MuJoCo replay with Viser visualization for pre-hardware validation."""

    def __init__(self, mjcf_path: str):
        self._mujoco = require("mujoco", "pip install mujoco")
        self._viser = require("viser", "pip install viser")
        self.model = self._mujoco.MjModel.from_xml_path(mjcf_path)
        self.data = self._mujoco.MjData(self.model)

    def validate(self, traj: RobotTrajectory) -> dict:
        """Replay in sim and report self-collisions / table contacts.

        Returns a dict of flags; raises nothing so callers can gate hardware on it.
        """
        raise NotImplementedError(
            "Step MuJoCo over traj, read ncon/contact geoms, and flag self / table "
            "collisions. Stream frames to Viser for inspection."
        )


def apply_initial_alignment(traj: RobotTrajectory, cfg: DeploymentConfig) -> RobotTrajectory:
    """Apply the manual (x, y, z, yaw) workspace alignment to object poses.

    Reconstruction is in camera coordinates; this rigid offset places it in the
    robot workspace. yaw is a rotation about world z.
    """
    x, y, z, yaw = cfg.initial_pose_xyzyaw
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    poses = traj.object_poses.copy()
    poses[:, :3] = poses[:, :3] @ Rz.T + np.array([x, y, z])
    out = RobotTrajectory(
        hand_joint_targets=traj.hand_joint_targets,
        object_poses=poses,
        success=traj.success, pos_error=traj.pos_error, rot_error=traj.rot_error,
        arm_joint_targets=traj.arm_joint_targets, control_hz=cfg.control_hz,
    )
    return out


def stream_commands(traj: RobotTrajectory, cfg: DeploymentConfig):
    """Generator yielding (t_seconds, hand_cmd, arm_cmd) at control_hz, half speed.

    Hook your robot driver to consume this. Kept hardware-agnostic on purpose.
    """
    dt = 1.0 / cfg.control_hz / max(cfg.playback_speed, 1e-6)
    for i in range(len(traj.hand_joint_targets)):
        arm = traj.arm_joint_targets[i] if traj.arm_joint_targets is not None else None
        yield i * dt, traj.hand_joint_targets[i], arm
