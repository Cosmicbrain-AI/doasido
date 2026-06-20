"""Retargeting rewards (paper Section 3.2, hyperparameters from Table 4).

Rollouts are scored on how well they track the reference plus physical-plausibility
penalties. The transition reward is one of the paper's three key innovations for
surviving noisy references.

Reward terms (defaults are Table 4 values):
  tracking
    object position   (pos_rew_scale       = 1.0)
    object rotation    (rot_rew_scale       = 0.3)
    hand base position (base_pos_rew_scale  = 0.1)
    hand base rotation (base_rot_rew_scale  = 0.03)
    finger joints      (joint_rew_scale     = 0.01)
    terminal           (terminal_rew_scale  = 10.0)
  penalties
    penetration        (penetration_penalty_scale = 3000.0)
    failed transition  (transition_penalty_scale  = 0.5)

Transition reward: rest <-> in-hand transitions are step-function events that soft
tracking rewards under-encourage on noisy references. We label each reference
timestep "resting" or "in-hand" by thresholding reference hand-object distance,
then penalize (1) missing object-floor contact during resting steps and
(2) missing hand-object contact during in-hand steps.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..utils.se3 import geodesic_angle


@dataclass
class RewardConfig:
    pos_rew_scale: float = 1.0
    rot_rew_scale: float = 0.3
    base_pos_rew_scale: float = 0.1
    base_rot_rew_scale: float = 0.03
    joint_rew_scale: float = 0.01
    terminal_rew_scale: float = 10.0
    penetration_penalty_scale: float = 3000.0
    transition_penalty_scale: float = 0.5
    contact_threshold: float = 0.02   # epsilon for the rest/in-hand stage label (m)


def label_transition_stages(ref_hand_obj_dist: np.ndarray, eps: float) -> np.ndarray:
    """Label each reference timestep: True = in-hand (close), False = resting (far)."""
    return np.asarray(ref_hand_obj_dist) < eps


def tracking_reward(
    obj_pos, obj_quat, ref_obj_pos, ref_obj_quat,
    hand_pos, hand_quat, ref_hand_pos, ref_hand_quat,
    joints, ref_joints, cfg: RewardConfig,
) -> float:
    """Negative weighted tracking error, summed over the components in Table 4."""
    r = 0.0
    r -= cfg.pos_rew_scale * float(np.linalg.norm(np.asarray(obj_pos) - np.asarray(ref_obj_pos)))
    r -= cfg.rot_rew_scale * geodesic_angle(obj_quat, ref_obj_quat)
    r -= cfg.base_pos_rew_scale * float(np.linalg.norm(np.asarray(hand_pos) - np.asarray(ref_hand_pos)))
    r -= cfg.base_rot_rew_scale * geodesic_angle(hand_quat, ref_hand_quat)
    r -= cfg.joint_rew_scale * float(np.linalg.norm(np.asarray(joints) - np.asarray(ref_joints)))
    return r


def penetration_penalty(max_penetration_depth: float, cfg: RewardConfig) -> float:
    """Penalize the optimizer for exploiting the simulator by clipping through contacts."""
    return -cfg.penetration_penalty_scale * max(0.0, float(max_penetration_depth))


def transition_penalty(
    in_hand_stage: bool,
    object_floor_contact: bool,
    hand_object_contact: bool,
    cfg: RewardConfig,
) -> float:
    """Constant penalty for a failed transition at this timestep.

    in-hand stage  but no hand-object contact   -> failed pickup / drop
    resting stage  but no object-floor contact  -> object floating instead of resting
    """
    if in_hand_stage and not hand_object_contact:
        return -cfg.transition_penalty_scale
    if (not in_hand_stage) and not object_floor_contact:
        return -cfg.transition_penalty_scale
    return 0.0


def rollout_return(per_step_rewards: np.ndarray, terminal_reward: float, cfg: RewardConfig) -> float:
    """Total return of a rollout: summed step rewards plus a scaled terminal bonus."""
    return float(np.sum(per_step_rewards) + cfg.terminal_rew_scale * terminal_reward)
