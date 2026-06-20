"""Mock adapters: synthetic stand-ins for every foundation model.

These let the orchestration run end to end with no GPU and no weights, generating
a plausible (not physically meaningful) hand-object trajectory. They exist so the
pipeline wiring and the novel algorithms can be exercised by the test suite and a
laptop smoke test. Do not mistake their output for real reconstruction.
"""

from __future__ import annotations

import numpy as np

from ...types import Pose
from .base import Adapter


def _unit_quat_from_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    half = angle / 2.0
    return np.array([np.cos(half), *(axis * np.sin(half))])


class MockSegmentation(Adapter):
    name = "mock_sam3"

    def __init__(self, h=120, w=160, seed=0):
        self.h, self.w = h, w
        self._rng = np.random.default_rng(seed)

    def segment(self, image, concept):
        mask = np.zeros((self.h, self.w), dtype=bool)
        cx, cy = self.w // 2, self.h // 2
        r = 20 if concept == "object" else 28
        yy, xx = np.mgrid[0:self.h, 0:self.w]
        offset = 0 if concept == "object" else 35
        mask[(xx - cx - offset) ** 2 + (yy - cy) ** 2 < r ** 2] = True
        return mask


class MockDepth(Adapter):
    name = "mock_moge"

    def __init__(self, h=120, w=160):
        self.h, self.w = h, w

    def infer(self, image):
        depth = np.full((self.h, self.w), 0.8, dtype=np.float64)
        K = np.array([[200.0, 0, self.w / 2], [0, 200.0, self.h / 2], [0, 0, 1]])
        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float64)
        z = depth
        x = (xx - K[0, 2]) * z / K[0, 0]
        y = (yy - K[1, 2]) * z / K[1, 1]
        points = np.stack([x, y, z], axis=-1)
        return depth, K, points


class MockHandTracker(Adapter):
    name = "mock_hawor"

    def __init__(self, num_verts=200):
        self.num_verts = num_verts

    def track(self, frames):
        out = []
        for i, _ in enumerate(frames):
            base = np.array([0.0, 0.0, 0.6 + 0.001 * i])
            verts = base + 0.05 * np.random.default_rng(i).standard_normal((self.num_verts, 3))
            joints = base + 0.04 * np.random.default_rng(i + 99).standard_normal((21, 3))
            out.append({"vertices": verts, "joints": joints})
        return out


class MockPointTracker(Adapter):
    name = "mock_bootstapir"

    def __init__(self, rotation_per_frame=0.05):
        self.rot = rotation_per_frame
        self._frames = None

    def set_clip(self, frames):
        self._frames = frames

    def track(self, points_xy, frame_a, frame_b):
        # Apply a small known rotation about the centroid so adaptive guidance has signal.
        c = points_xy.mean(axis=0)
        theta = self.rot * (frame_b - frame_a)
        R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        nxt = (points_xy - c) @ R.T + c
        valid = np.ones(len(points_xy), dtype=bool)
        return nxt, valid


class MockObjectModel(Adapter):
    name = "mock_sam3d"
    pose_dim = 13

    def __init__(self, seed=0):
        self._rng = np.random.default_rng(seed)

    def generate_mesh(self, image, mask):
        verts = self._rng.standard_normal((50, 3)) * 0.03
        faces = self._rng.integers(0, 50, size=(80, 3))
        shape_latent = np.zeros(8)
        return verts, faces, shape_latent

    def encode_condition(self, image, mask):
        return {"mask_centroid": np.array(np.nonzero(mask)).mean(axis=1) if mask.any() else np.zeros(2)}

    def velocity(self, x_shape, x_pose, t, condition):
        # Trivial straight-line flow toward zero; the guidance blend supplies structure.
        return -x_shape, -x_pose

    def decode_pose(self, x_pose) -> Pose:
        x_pose = np.asarray(x_pose, dtype=np.float64)
        t = x_pose[:3]
        q = x_pose[3:7] if x_pose.shape[0] >= 7 else np.array([1.0, 0, 0, 0])
        if np.linalg.norm(q) < 1e-6:
            q = np.array([1.0, 0, 0, 0])
        return Pose(t=t, q=q)

    def render_mask(self, pose: Pose, shape_latent, condition):
        # Project a small disk at the pose translation into a fixed image grid.
        h, w = 120, 160
        m = np.zeros((h, w), dtype=bool)
        cx = int(np.clip(w / 2 + pose.t[0] * 200, 0, w - 1))
        cy = int(np.clip(h / 2 + pose.t[1] * 200, 0, h - 1))
        yy, xx = np.mgrid[0:h, 0:w]
        m[(xx - cx) ** 2 + (yy - cy) ** 2 < 18 ** 2] = True
        return m
