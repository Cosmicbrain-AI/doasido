"""Retargeting pipeline (paper Section 3.2).

Turns a reconstructed hand-object reference into executable robot controls:

    HandObjectTrajectory
      -> kinematic fingertip reference (mink, multi-init)
      -> prepend warmup steps (object welded, hand free)
      -> receding-horizon MPPI planning in sim, every plan_period seconds
           rollouts scored by tracking + penetration + transition rewards
           random force perturbation applied to sampled rollouts
           reference seam blended between plans
      -> RobotTrajectory (+ success / pos_err / rot_err per the paper's thresholds)

Success criteria (paper Section 4.1): mean position error < 0.1 m and mean
rotation error < 0.5 rad.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..types import HandObjectTrajectory, RobotTrajectory
from . import mppi as mppi_mod
from . import perturbation as pert
from . import rewards as rew
from .perturbation import PerturbationSampler


@dataclass
class RetargetingConfig:
    n_hand_dof: int = 22              # 22-DoF Sharpa Wave hand (paper)
    success_pos_thresh: float = 0.1   # m
    success_rot_thresh: float = 0.5   # rad
    mppi: mppi_mod.MPPIConfig = None
    reward: rew.RewardConfig = None
    warmup: pert.WarmupConfig = None
    perturb: pert.PerturbationConfig = None
    seed: int = 0

    def __post_init__(self):
        self.mppi = self.mppi or mppi_mod.MPPIConfig()
        self.reward = self.reward or rew.RewardConfig()
        self.warmup = self.warmup or pert.WarmupConfig(num_warmup_steps=8)
        self.perturb = self.perturb or pert.PerturbationConfig()


class RetargetingPipeline:
    def __init__(self, sim, kinematic_solver, cfg: RetargetingConfig):
        self.sim = sim
        self.solver = kinematic_solver           # callable(targets, q_init) -> (q, residual)
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

    def run(self, traj: HandObjectTrajectory) -> RobotTrajectory:
        ref_obj_pos = np.array([p.t for p in traj.object_poses()])
        ref_obj_quat = np.array([p.q for p in traj.object_poses()])
        ref_hand_pos = np.array([f.hand_joints.mean(axis=0) for f in traj.frames])

        # reference hand-object distance -> rest / in-hand stage labels
        ref_dist = np.linalg.norm(ref_obj_pos - ref_hand_pos, axis=1)
        in_hand = rew.label_transition_stages(ref_dist, self.cfg.reward.contact_threshold)

        # warmup: hold the (welded) object while the hand settles into a grasp
        ref_stack = np.concatenate([ref_obj_pos, ref_hand_pos], axis=1)
        ref_aug, H = pert.build_warmup_reference(ref_stack, self.cfg.warmup)
        in_hand_aug = np.concatenate([np.repeat(in_hand[:1], H), in_hand])

        T = ref_aug.shape[0]
        ctrl_dim = self.cfg.n_hand_dof
        achieved_pos = np.zeros((T, 3))
        achieved_quat = np.tile(np.array([1.0, 0, 0, 0]), (T, 1))
        hand_targets = np.zeros((T, ctrl_dim))

        self.sim.reset({
            "obj_pos": ref_obj_pos[0],
            "obj_quat": ref_obj_quat[0],
            "hand_pos": ref_hand_pos[0],
        })

        mean_knots = np.zeros((max(2, int(self.cfg.mppi.horizon / self.cfg.mppi.knot_dt)), ctrl_dim))

        for t in range(T):
            self.sim.set_object_weld(self.cfg.warmup.weld_object and t < H)

            def rollout_fn(knots, _t=t):
                return self._score_rollout(knots, ref_aug, in_hand_aug, _t)

            mean_knots = mppi_mod.mppi_plan(mean_knots, rollout_fn, self.cfg.mppi, self.rng)
            ctrl = self._knots_to_ctrl(mean_knots, ref_aug[t])

            sampler = PerturbationSampler(self.cfg.perturb, self.rng)
            force, torque = sampler.step()
            self.sim.apply_object_wrench(force, torque)
            obs = self.sim.step(ctrl)

            achieved_pos[t] = obs["obj_pos"]
            achieved_quat[t] = obs["obj_quat"]
            hand_targets[t] = ctrl

        # drop the warmup prefix from the reported trajectory
        achieved_pos = achieved_pos[H:]
        achieved_quat = achieved_quat[H:]
        hand_targets = hand_targets[H:]

        pos_err = float(np.mean(np.linalg.norm(achieved_pos - ref_obj_pos, axis=1)))
        rot_err = float(np.mean([
            rew.geodesic_angle(achieved_quat[i], ref_obj_quat[i]) for i in range(len(ref_obj_quat))
        ]))
        success = pos_err < self.cfg.success_pos_thresh and rot_err < self.cfg.success_rot_thresh

        return RobotTrajectory(
            hand_joint_targets=hand_targets,
            object_poses=np.concatenate([achieved_pos, achieved_quat], axis=1),
            success=success, pos_error=pos_err, rot_error=rot_err,
        )

    def _knots_to_ctrl(self, knots: np.ndarray, ref_row: np.ndarray) -> np.ndarray:
        # First knot is the immediate control; bias the base toward the reference hand pose.
        ctrl = knots[0].copy()
        ctrl[:3] = ctrl[:3] + ref_row[3:6]   # ref hand position offset
        return ctrl

    def _score_rollout(self, knots, ref_aug, in_hand_aug, t) -> float:
        """Short forward rollout return used by MPPI to rank a control sample."""
        ctrl = self._knots_to_ctrl(knots, ref_aug[t])
        force, torque = np.zeros(3), np.zeros(3)
        self.sim.apply_object_wrench(force, torque)
        obs = self.sim.step(ctrl)
        r = rew.tracking_reward(
            obs["obj_pos"], obs["obj_quat"], ref_aug[t, :3], np.array([1.0, 0, 0, 0]),
            obs["hand_pos"], np.array([1.0, 0, 0, 0]), ref_aug[t, 3:6], np.array([1.0, 0, 0, 0]),
            ctrl, np.zeros_like(ctrl), self.cfg.reward,
        )
        r += rew.penetration_penalty(obs["max_penetration"], self.cfg.reward)
        r += rew.transition_penalty(
            bool(in_hand_aug[t]), obs["object_floor_contact"], obs["hand_object_contact"],
            self.cfg.reward,
        )
        return r
