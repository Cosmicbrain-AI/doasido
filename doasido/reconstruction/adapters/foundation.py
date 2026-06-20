"""Concrete adapters for each foundation-model dependency.

These wire the actual upstream repos to the interfaces the pipeline expects.
They are intentionally thin: the upstream call is isolated to one method so that
when an API drifts you fix it in one place. Weight paths are config-driven.

Dependency map (repo -> what we use it for):
  SAM 3        facebookresearch/sam3            hand + object segmentation
  MoGe         microsoft/MoGe                   metric depth + camera intrinsics
  SAM 3D       facebookresearch/sam-3d-objects  object mesh + flow-matching backbone
  HaWoR        ThunderVVV/HaWoR                 world-space hand mesh + joints
  BootsTAPIR   google-deepmind/tapnet           2D point tracking for adaptive guidance
  GeoCalib     cvg/GeoCalib                     single-image gravity / horizon
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...types import Pose
from .base import Adapter, require


@dataclass
class SegmentationAdapter(Adapter):
    """SAM 3 concept segmentation. Produces hand and object masks per frame."""

    checkpoint: str
    device: str = "cuda"
    name: str = "sam3"

    def __post_init__(self):
        sam3 = require(
            "sam3",
            "pip install git+https://github.com/facebookresearch/sam3.git",
            "see the SAM 3 model card for checkpoint download",
        )
        self._model = sam3.build_sam3(self.checkpoint).to(self.device).eval()

    def segment(self, image: np.ndarray, concept: str) -> np.ndarray:
        """Return a (H, W) bool mask for the given text concept ('hand' / object name)."""
        return self._model.predict_concept(image, concept).astype(bool)


@dataclass
class DepthAdapter(Adapter):
    """MoGe metric depth and intrinsics. SAM 3D was trained on MoGe pointmaps, so
    we use MoGe here too for consistency (paper Appendix A)."""

    checkpoint: str = "Ruicheng/moge-2-vitl"
    device: str = "cuda"
    name: str = "moge"

    def __post_init__(self):
        moge = require(
            "moge.model.v2",
            "pip install git+https://github.com/microsoft/MoGe.git",
        )
        self._model = moge.MoGeModel.from_pretrained(self.checkpoint).to(self.device).eval()

    def infer(self, image: np.ndarray):
        """Return (depth (H,W), intrinsics (3,3), pointmap (H,W,3))."""
        out = self._model.infer(image)
        return out["depth"], out["intrinsics"], out["points"]


@dataclass
class HandTrackerAdapter(Adapter):
    """HaWoR world-space hand reconstruction. Used as-is (paper Section 3.1)."""

    checkpoint: str
    device: str = "cuda"
    name: str = "hawor"

    def __post_init__(self):
        self._hawor = require(
            "hawor",
            "clone github.com/ThunderVVV/HaWoR and pip install -e it",
            "download HaWoR + WiLoR checkpoints per its README",
        )
        self._model = self._hawor.load_model(self.checkpoint, self.device)

    def track(self, frames: list[np.ndarray]):
        """Return per-frame dicts with 'vertices' (V,3) and 'joints' (21,3), near-metric."""
        return self._hawor.run(self._model, frames)


@dataclass
class PointTrackerAdapter(Adapter):
    """BootsTAPIR 2D point tracking for the adaptive-guidance rotation estimate."""

    checkpoint: str
    device: str = "cuda"
    name: str = "bootstapir"

    def __post_init__(self):
        self._tap = require(
            "tapnet",
            "pip install git+https://github.com/google-deepmind/tapnet.git",
            "download the BootsTAPIR checkpoint per the tapnet README",
        )
        self._frames = None
        self._model = self._tap.load_bootstapir(self.checkpoint, self.device)

    def set_clip(self, frames: list[np.ndarray]) -> None:
        self._frames = frames

    def track(self, points_xy: np.ndarray, frame_a: int, frame_b: int):
        """Track points from frame_a to frame_b. Returns (next_xy (N,2), valid (N,))."""
        tracks, visible = self._model.track_points(self._frames, points_xy, frame_a, frame_b)
        return tracks, visible.astype(bool)


@dataclass
class ObjectModelAdapter(Adapter):
    """SAM 3D image-to-3D backbone, exposed as the FlowBackbone the tracker needs.

    SAM 3D is a flow-matching generative model over joint (shape, pose). We expose
    its velocity field, latent codec, and a silhouette renderer. The guidance math
    (Eq. 1) lives entirely in guided_diffusion_tracker; this adapter only provides
    the learned pieces.
    """

    checkpoint: str
    device: str = "cuda"
    pose_dim: int = 13                 # paper: D_p = 13 pose dims
    name: str = "sam3d"

    def __post_init__(self):
        self._sam3d = require(
            "sam3d_objects",
            "clone github.com/facebookresearch/sam-3d-objects and pip install -e it",
            "accept the license and download SAM 3D Objects weights",
        )
        self._model = self._sam3d.load(self.checkpoint, self.device)

    def generate_mesh(self, image: np.ndarray, mask: np.ndarray):
        """Anchor-frame mesh generation. Returns (vertices (V,3), faces (F,3), shape_latent)."""
        out = self._model.image_to_3d(image, mask)
        return out["vertices"], out["faces"], out["shape_latent"]

    # ---- FlowBackbone interface -------------------------------------------------
    def encode_condition(self, image: np.ndarray, mask: np.ndarray):
        return self._model.encode_condition(image, mask)

    def velocity(self, x_shape, x_pose, t: float, condition):
        return self._model.velocity(x_shape, x_pose, t, condition)

    def decode_pose(self, x_pose) -> Pose:
        t, q = self._model.decode_pose(x_pose)
        return Pose(t=t, q=q)

    def render_mask(self, pose: Pose, shape_latent, condition) -> np.ndarray:
        return self._model.render_silhouette(pose.t, pose.q, shape_latent, condition).astype(bool)


@dataclass
class GravityAdapter(Adapter):
    """GeoCalib single-image gravity estimation for trajectory gravity alignment."""

    device: str = "cuda"
    name: str = "geocalib"

    def __post_init__(self):
        gc = require(
            "geocalib",
            "pip install geocalib",
        )
        self._model = gc.GeoCalib().to(self.device)

    def align(self, poses):
        # Estimate up-vector from the anchor frame and rotate poses so up is +z.
        # Left thin on purpose: the rotation composition is project-specific.
        raise NotImplementedError(
            "Wire GeoCalib up-vector estimation to your world-frame convention here."
        )
