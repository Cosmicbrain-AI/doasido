"""Human-data filtering playbook (paper Section 4.5).

The paper's most commercially relevant finding: of 2,000 100DOH clips (already
pre-filtered for hand-object interaction), only ~9% had meaningful interaction
and only ~4% survived the full reconstruction quality check, a 20x penalty for
not filtering. This module turns that audit into a reusable filter so you can
estimate usable yield before spending reconstruction compute.

Each check returns a RejectReason or None. Run cheap checks first.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class RejectReason(str, Enum):
    NO_INTERACTION = "no_meaningful_interaction"
    OUT_OF_FRAME = "hand_or_object_out_of_frame"
    NO_ACTIVITY = "no_activity_or_shot_boundary"
    CAMERA_MOTION = "excessive_camera_motion"
    MESH_FAILURE = "object_mesh_failure"
    OTHER = "other"


@dataclass
class FilterConfig:
    min_interaction_frac: float = 0.3     # fraction of frames with hand-object contact
    boundary_margin_px: int = 5           # mask must stay this far from the edge
    min_activity: float = 0.01            # min normalized hand displacement over clip
    max_camera_motion: float = 0.5        # max background flow magnitude (normalized)


@dataclass
class FilterReport:
    total: int = 0
    rejected: dict = field(default_factory=dict)
    survivors: list = field(default_factory=list)

    def summary(self) -> dict:
        out = {"total": self.total, "survivors": len(self.survivors)}
        out.update({r.value: self.rejected.get(r, 0) for r in RejectReason})
        out["survival_rate"] = len(self.survivors) / self.total if self.total else 0.0
        return out


def check_interaction(hand_obj_contact: np.ndarray, cfg: FilterConfig):
    if hand_obj_contact.mean() < cfg.min_interaction_frac:
        return RejectReason.NO_INTERACTION
    return None


def check_in_frame(obj_masks, hand_masks, h: int, w: int, cfg: FilterConfig):
    m = cfg.boundary_margin_px
    for masks in (obj_masks, hand_masks):
        for mask in masks:
            ys, xs = np.nonzero(mask)
            if len(xs) == 0:
                continue
            if xs.min() < m or ys.min() < m or xs.max() > w - 1 - m or ys.max() > h - 1 - m:
                return RejectReason.OUT_OF_FRAME
    return None


def check_activity(hand_positions: np.ndarray, cfg: FilterConfig):
    disp = np.linalg.norm(hand_positions[-1] - hand_positions[0])
    span = np.linalg.norm(hand_positions.max(0) - hand_positions.min(0)) + 1e-9
    if (disp / span) < cfg.min_activity:
        return RejectReason.NO_ACTIVITY
    return None


def check_camera_motion(bg_flow_magnitude: float, cfg: FilterConfig):
    if bg_flow_magnitude > cfg.max_camera_motion:
        return RejectReason.CAMERA_MOTION
    return None


def filter_clip(clip_features: dict, cfg: FilterConfig):
    """Run all checks on one clip's precomputed features. Returns RejectReason | None."""
    checks = [
        check_interaction(clip_features["hand_obj_contact"], cfg),
        check_in_frame(clip_features["obj_masks"], clip_features["hand_masks"],
                       clip_features["h"], clip_features["w"], cfg),
        check_activity(clip_features["hand_positions"], cfg),
        check_camera_motion(clip_features["bg_flow"], cfg),
    ]
    if clip_features.get("mesh_failed", False):
        checks.append(RejectReason.MESH_FAILURE)
    for reason in checks:
        if reason is not None:
            return reason
    return None


def run_playbook(clips: list[dict], cfg: FilterConfig) -> FilterReport:
    report = FilterReport(total=len(clips))
    for i, clip in enumerate(clips):
        reason = filter_clip(clip, cfg)
        if reason is None:
            report.survivors.append(i)
        else:
            report.rejected[reason] = report.rejected.get(reason, 0) + 1
    return report
