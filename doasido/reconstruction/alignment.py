"""Hand-object alignment (paper Section 3.1, Appendix A).

Hand (HaWoR) and object (SAM3D + MoGe pointmap) are reconstructed independently
and at different scales. We treat the HaWoR hand as the metric reference and
register the object into hand space, per frame:

  1. c_hand^H : centroid of the visible HaWoR hand mesh (ray-cast through mask),
                in near-metric hand units.
  2. c_hand^M : centroid of the same pixels in the MoGe pointmap (object scale).
  3. c_obj^M  : centroid of all object-mask pixels in the MoGe pointmap.
  4. scale k = z(c_hand^H) / z(c_hand^M)   (ratio of depth components).
  5. target  obj_target = c_hand^H + k * (c_obj^M - c_hand^M).
  6. solve a 1-D least squares for the translation scale s that slides the mesh
     along its camera viewing ray to best hit obj_target, orientation fixed:
         s* = t^T (obj_target - c_mesh) / (t^T t)
  7. align the whole trajectory to gravity (GeoCalib adapter).
"""

from __future__ import annotations

import numpy as np


def per_frame_scale(c_hand_H: np.ndarray, c_hand_M: np.ndarray) -> float:
    """Scale from the depth (z) components of the two hand centroids: k = z_H / z_M."""
    z_H = float(c_hand_H[2])
    z_M = float(c_hand_M[2])
    if abs(z_M) < 1e-9:
        return 1.0
    return z_H / z_M


def object_target_position(
    c_hand_H: np.ndarray,
    c_hand_M: np.ndarray,
    c_obj_M: np.ndarray,
    k: float,
) -> np.ndarray:
    """obj_target = c_hand^H + k * (c_obj^M - c_hand^M)."""
    return np.asarray(c_hand_H) + k * (np.asarray(c_obj_M) - np.asarray(c_hand_M))


def solve_translation_scale(t_ray: np.ndarray, c_mesh: np.ndarray, obj_target: np.ndarray) -> float:
    """1-D least-squares translation scale along the camera viewing ray.

    obj_pos(s) = c_mesh + s * t_ray, minimize ||obj_pos(s) - obj_target||^2:
        s* = t^T (obj_target - c_mesh) / (t^T t)
    """
    t_ray = np.asarray(t_ray, dtype=np.float64)
    num = float(t_ray @ (np.asarray(obj_target) - np.asarray(c_mesh)))
    den = float(t_ray @ t_ray)
    return num / den if den > 1e-12 else 0.0


def align_object_to_hand(
    c_hand_H: np.ndarray,
    c_hand_M: np.ndarray,
    c_obj_M: np.ndarray,
    t_ray: np.ndarray,
    c_mesh: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Full per-frame alignment. Returns (obj_target, scale_k, translation_scale_s)."""
    k = per_frame_scale(c_hand_H, c_hand_M)
    obj_target = object_target_position(c_hand_H, c_hand_M, c_obj_M, k)
    s = solve_translation_scale(t_ray, c_mesh, obj_target)
    return obj_target, k, s


def gravity_align(poses, gravity_calibrator):
    """Rotate the trajectory so up is +z, using a GeoCalib-style adapter.

    gravity_calibrator.estimate_up() -> (3,) gravity direction in current frame.
    The returned rotation maps that direction onto world -z.
    """
    return gravity_calibrator.align(poses)
