"""SE(3) / SO(3) helpers.

Quaternions are stored (w, x, y, z) and assumed unit-norm. Only the operations
the pipeline actually needs are implemented, kept dependency-light (numpy only)
so the core algorithms run anywhere.
"""

from __future__ import annotations

import numpy as np


def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.clip(n, 1e-12, None)


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """Unit quaternion (w, x, y, z) -> (3, 3) rotation matrix."""
    w, x, y, z = quat_normalize(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ])


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z), numerically stable branch form."""
    R = np.asarray(R, dtype=np.float64)
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return quat_normalize(np.array([w, x, y, z]))


def geodesic_angle(q1: np.ndarray, q2: np.ndarray) -> float:
    """Geodesic distance on SO(3) in radians: 2 * arccos(|<q1, q2>|).

    This is the rotational term in the weighted SE(3) distance of Eq. 3.
    """
    q1 = quat_normalize(q1)
    q2 = quat_normalize(q2)
    dot = np.abs(np.clip(np.dot(q1, q2), -1.0, 1.0))
    return float(2.0 * np.arccos(dot))


def se3_distance(t1, q1, t2, q2, w_t: float = 1.0, w_r: float = 1.0) -> float:
    """Weighted SE(3) distance from Eq. 3:

        d = w_t * ||t_i - t_j||_2  +  w_r * 2 * arccos(|<q_i, q_j>|)
    """
    trans = np.linalg.norm(np.asarray(t1) - np.asarray(t2))
    rot = geodesic_angle(q1, q2)
    return float(w_t * trans + w_r * rot)


def umeyama_2d(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray]:
    """Closed-form 2D rigid transform (rotation only here) fit by SVD.

    Used by adaptive guidance: fit the in-plane rigid motion of tracked points
    between consecutive frames. Returns (rotation_angle_rad, R_2x2).
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    src_c = src - src.mean(axis=0, keepdims=True)
    dst_c = dst - dst.mean(axis=0, keepdims=True)
    H = src_c.T @ dst_c
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, d])
    R = Vt.T @ D @ U.T
    angle = float(np.arctan2(R[1, 0], R[0, 0]))
    return angle, R
