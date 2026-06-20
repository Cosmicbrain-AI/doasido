"""Reconstruction pipeline (paper Section 3.1).

Chains the foundation-model adapters and the novel tracking/alignment into a
single metric 4D hand-object trajectory:

    frames
      -> SAM 3 segmentation (hand, object masks)
      -> MoGe depth + intrinsics + pointmap
      -> HaWoR hand tracking (whole clip)
      -> SAM 3D anchor-frame mesh (fixed shape)
      -> adaptive guidance schedule from BootsTAPIR point tracks
      -> per-frame guided-diffusion object pose tracking + SE(3) clustering
      -> per-frame hand-object alignment
      -> gravity alignment
      -> HandObjectTrajectory

Every model is an injected adapter, so this same orchestration runs with real
weights or with the mocks.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import numpy as np

from ..types import FrameReconstruction, HandObjectTrajectory, Pose
from . import adaptive_guidance as ag
from . import alignment as al
from . import guided_diffusion_tracker as gdt
from . import pose_selection as ps


@dataclass
class ReconstructionConfig:
    object_concept: str = "object"
    anchor_frame: int = 0
    fps: float = 30.0
    tracker: gdt.TrackerConfig = None
    selection: ps.SelectionConfig = None
    guidance: ag.AdaptiveGuidanceConfig = None
    seed: int = 0

    def __post_init__(self):
        self.tracker = self.tracker or gdt.TrackerConfig()
        self.selection = self.selection or ps.SelectionConfig()
        self.guidance = self.guidance or ag.AdaptiveGuidanceConfig()


class ReconstructionPipeline:
    def __init__(self, segmenter, depth, hand_tracker, object_model,
                 point_tracker, cfg: ReconstructionConfig, gravity=None):
        self.seg = segmenter
        self.depth = depth
        self.hands = hand_tracker
        self.obj = object_model
        self.points = point_tracker
        self.gravity = gravity
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

    def run(self, frames: list[np.ndarray]) -> HandObjectTrajectory:
        n = len(frames)

        # 1. segmentation
        obj_masks = [self.seg.segment(f, self.cfg.object_concept) for f in frames]
        hand_masks = [self.seg.segment(f, "hand") for f in frames]

        # 2. depth + intrinsics + pointmaps
        depth_out = [self.depth.infer(f) for f in frames]

        # 3. hand tracking over the whole clip
        hand_out = self.hands.track(frames)

        # 4. anchor-frame object mesh (fixed shape, paper's key assumption for rigid objects)
        a = self.cfg.anchor_frame
        verts, faces, shape_anchor = self.obj.generate_mesh(frames[a], obj_masks[a])

        # 5. adaptive guidance schedule
        if hasattr(self.points, "set_clip"):
            self.points.set_clip(frames)
        alpha_p = ag.compute_alpha_schedule(self.points, obj_masks, self.rng, self.cfg.guidance)

        # 6. per-frame guided-diffusion tracking with SE(3)-clustering selection
        selector = partial(_select, cfg=self.cfg.selection)
        prev_pose_latent = self._anchor_pose_latent()
        object_poses: list[Pose] = []
        for k in range(n):
            pose, prev_pose_latent = gdt.track_frame(
                self.obj, frames[k], obj_masks[k], shape_anchor,
                prev_pose_latent, float(alpha_p[k]), self.cfg.tracker, self.rng, selector,
            )
            object_poses.append(pose)

        # 7. per-frame hand-object alignment into metric hand space
        aligned_poses = self._align(object_poses, hand_out, depth_out, obj_masks, hand_masks)

        # 8. gravity alignment (optional adapter)
        gravity_aligned = False
        if self.gravity is not None:
            aligned_poses = al.gravity_align(aligned_poses, self.gravity)
            gravity_aligned = True

        # assemble
        traj = HandObjectTrajectory(
            object_mesh=verts, object_faces=faces, fps=self.cfg.fps,
            gravity_aligned=gravity_aligned,
        )
        for k in range(n):
            depth_k, K_k, _ = depth_out[k]
            traj.frames.append(FrameReconstruction(
                frame_index=k,
                hand_vertices=hand_out[k]["vertices"],
                hand_joints=hand_out[k]["joints"],
                object_pose=aligned_poses[k],
                object_mask=obj_masks[k],
                hand_mask=hand_masks[k],
                depth=depth_k,
                intrinsics=K_k,
            ))
        return traj

    def _anchor_pose_latent(self):
        # Identity-ish pose latent (t=0, q=identity) padded to pose_dim.
        z = np.zeros(self.obj.pose_dim)
        if self.obj.pose_dim >= 7:
            z[3] = 1.0  # quaternion w
        return z

    def _align(self, object_poses, hand_out, depth_out, obj_masks, hand_masks):
        aligned = []
        for k, pose in enumerate(object_poses):
            _, _, points = depth_out[k]
            hverts = hand_out[k]["vertices"]
            c_hand_H = hverts.mean(axis=0)
            c_hand_M = _masked_pointmap_centroid(points, hand_masks[k])
            c_obj_M = _masked_pointmap_centroid(points, obj_masks[k])
            obj_target, k_scale, s = al.align_object_to_hand(
                c_hand_H, c_hand_M, c_obj_M, t_ray=pose.t, c_mesh=np.zeros(3),
            )
            aligned.append(Pose(t=obj_target, q=pose.q))
        return aligned


def _masked_pointmap_centroid(points: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if mask.any():
        return points[mask].mean(axis=0)
    return np.zeros(3)


def _select(cand_poses, cand_masks, target_mask, cfg):
    pose, idx = ps.select_pose(cand_poses, cand_masks, target_mask, cfg)
    return pose, idx
