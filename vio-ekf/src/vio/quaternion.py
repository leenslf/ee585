"""Rotation math (Hamilton convention, [w, x, y, z], q maps body -> world).

The filter state holds only the heading psi; quaternions are used for the 3D ground
truth on disk and for frame conversion.


TODO:
- CARLA (left-handed, degrees) -> our right-handed frame; see docs/conventions.md
"""

import numpy as np


def wrap_angle(a: float) -> float:
    """Wrap an angle to (-pi, pi]."""
    return float(np.arctan2(np.sin(a), np.cos(a)))


def rot_z(psi: float) -> np.ndarray:
    """(3, 3) rotation about world z by psi [rad]."""
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def lift_planar_pose(pose: np.ndarray, z0: float) -> tuple[np.ndarray, np.ndarray]:
    """Planar pose (x, y, psi) -> 3D body pose (R_WB, t_WB) with roll = pitch = 0, z = z0.

    Used wherever a planar estimate has to go through the 3D camera model
    (camera.visible_landmarks): the EKF camera update and the vision-only prior.
    """
    x, y, psi = pose
    return rot_z(psi), np.array([x, y, z0])


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """Unit quaternion(s) [w, x, y, z] -> rotation matrix(ces) (Solà 2017, eq. 115).

    Args:
        q: (4,) or (N, 4) quaternions [w, x, y, z] (Hamilton). Normalized here, so small
           rounding errors from the CSV do not skew R.

    Returns:
        (3, 3) or (N, 3, 3). For the GT q_WB this is R_WB: v_W = R_WB v_B.
    """
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    R = np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y),
        2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y),
    ], axis=-1)
    return R.reshape(q.shape[:-1] + (3, 3))


def yaw_from_quat(q: np.ndarray) -> np.ndarray:
    """Heading psi [rad] of q_WB, in (-pi, pi]: the angle of the body x-axis from world x.

    Args:
        q: (4,) or (N, 4) quaternions [w, x, y, z].

    Returns:
        scalar or (N,) psi.
    """
    R = quat_to_rot(q)
    return np.arctan2(R[..., 1, 0], R[..., 0, 0])


def rpy_deg_to_rot(rpy_deg: list[float] | np.ndarray) -> np.ndarray:
    """Intrinsic ZYX Euler angles (roll, pitch, yaw) in degrees -> (3, 3) rotation matrix."""
    r, p, y = np.radians(rpy_deg)
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ], dtype=np.float64)


def carla_rpy_deg_to_quat(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """CARLA left-handed (roll, pitch, yaw) [deg] -> right-handed Hamilton [w, x, y, z].

    Per docs/conventions.md: flip y -> roll and yaw negate, pitch keeps its sign.
    """
    r = np.radians(-roll_deg)
    p = np.radians(pitch_deg)
    y = np.radians(-yaw_deg)
    cr, sr = np.cos(r * 0.5), np.sin(r * 0.5)
    cp, sp = np.cos(p * 0.5), np.sin(p * 0.5)
    cy, sy = np.cos(y * 0.5), np.sin(y * 0.5)
    q = np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=np.float64)
    return q / np.linalg.norm(q)