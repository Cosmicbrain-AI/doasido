"""Per-frame candidate pose selection (paper Section 3.1, Appendix A).

The guided sampler is stochastic, so at each frame it draws N candidate poses
(sharing the fixed shape) and we must pick one.

The principled choice ranks candidates by the flow model's exact conditional
log-density over poses (Eq. 2). That is correct but costs ~N * T * (1 + D_p)
backbone passes per frame (the paper estimates ~8.7k), two orders of magnitude
above generation, so it is unusable at video scale.

The paper's practical choice, implemented here, is a clustering heuristic that
adds essentially zero cost over generation:
  1. cluster the N candidates under the weighted SE(3) distance (Eq. 3),
  2. discard clusters below a minimum size as outliers,
  3. rank surviving clusters by 2D silhouette IoU against the input mask,
  4. return the best cluster's representative pose.

Empirically confident samples concentrate on one mode while estimator noise
scatters across SE(3), so consensus filtering recovers the mode-best pose.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..types import Pose
from ..utils.se3 import se3_distance


@dataclass
class SelectionConfig:
    w_t: float = 1.0                # translation weight in SE(3) distance (Eq. 3)
    w_r: float = 0.3                # rotation weight in SE(3) distance
    cluster_eps: float = 0.15       # max intra-cluster SE(3) distance
    min_cluster_size: int = 3       # clusters smaller than this are outliers


def _pairwise_se3(poses: list[Pose], cfg: SelectionConfig) -> np.ndarray:
    n = len(poses)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = se3_distance(
                poses[i].t, poses[i].q, poses[j].t, poses[j].q,
                w_t=cfg.w_t, w_r=cfg.w_r,
            )
            D[i, j] = D[j, i] = d
    return D


def _greedy_cluster(D: np.ndarray, eps: float) -> list[list[int]]:
    """Single-linkage-style greedy clustering under threshold eps.

    Lightweight on purpose: N is tiny (25 in the paper), so an O(N^2) pass with a
    flood fill over the eps-neighborhood graph is plenty and avoids a scikit-learn
    dependency in the core path.
    """
    n = D.shape[0]
    unassigned = set(range(n))
    clusters: list[list[int]] = []
    while unassigned:
        seed = unassigned.pop()
        comp = [seed]
        frontier = [seed]
        while frontier:
            cur = frontier.pop()
            neighbors = [j for j in list(unassigned) if D[cur, j] <= eps]
            for j in neighbors:
                unassigned.discard(j)
                comp.append(j)
                frontier.append(j)
        clusters.append(comp)
    return clusters


def select_pose(
    candidates: list[Pose],
    candidate_masks: np.ndarray,
    target_mask: np.ndarray,
    cfg: SelectionConfig,
) -> tuple[Pose, int]:
    """Pick the consensus pose from N candidates.

    candidates: list of N Pose.
    candidate_masks: (N, H, W) bool, each candidate's rendered silhouette.
    target_mask: (H, W) bool, the observed object mask for this frame.
    Returns (chosen_pose, chosen_index).
    """
    D = _pairwise_se3(candidates, cfg)
    clusters = _greedy_cluster(D, cfg.cluster_eps)
    clusters = [c for c in clusters if len(c) >= cfg.min_cluster_size] or clusters

    best_iou, best_idx = -1.0, 0
    tgt = target_mask.astype(bool)
    for cluster in clusters:
        # cluster medoid: member minimizing total intra-cluster distance
        sub = D[np.ix_(cluster, cluster)]
        medoid = cluster[int(np.argmin(sub.sum(axis=1)))]
        iou = _mask_iou(candidate_masks[medoid].astype(bool), tgt)
        if iou > best_iou:
            best_iou, best_idx = iou, medoid
    return candidates[best_idx], best_idx


def log_density_select(log_densities: np.ndarray, candidates: list[Pose]) -> tuple[Pose, int]:
    """Reference selector ranking by exact flow log-density (Eq. 2).

    Provided for parity experiments (paper Table 5). Computing log_densities is
    the expensive part and lives in the SAM3D adapter; here we just argmax.
    """
    idx = int(np.argmax(log_densities))
    return candidates[idx], idx


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union > 0 else 0.0
