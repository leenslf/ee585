"""Rotation math (Hamilton convention, [w, x, y, z], q maps body -> world).

The EKF state holds attitude as ZYX Euler angles (roll, pitch, yaw): see the Euler-angle
section. Quaternions are used for the 3D ground truth on disk and for frame conversion.
The planar helpers (rot_z, lift_planar_pose) are used by vision_only.py.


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


# ---------------------------------------------------------------- Euler angles (EKF attitude)
# ZYX convention, radians: R_WB = R_z(yaw) R_y(pitch) R_x(roll), same as rpy_deg_to_rot.
# Singular at pitch = +-90 deg, which a car never reaches.

def _rx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _ry(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _drx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[0.0, 0.0, 0.0], [0.0, -s, -c], [0.0, c, -s]])


def _dry(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[-s, 0.0, c], [0.0, 0.0, 0.0], [-c, 0.0, -s]])


def _drz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[-s, -c, 0.0], [c, -s, 0.0], [0.0, 0.0, 0.0]])


def euler_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """(3, 3) R_WB = R_z(yaw) R_y(pitch) R_x(roll), angles in rad.

    Used by the process model (rotate the accelerometer into W) and the camera model
    (bring landmarks into B)."""
    return rot_z(yaw) @ _ry(pitch) @ _rx(roll)


def euler_to_rot_derivatives(
    roll: float, pitch: float, yaw: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """dR/droll, dR/dpitch, dR/dyaw of euler_to_rot, each (3, 3).

    Used by the Jacobians: F (how an attitude error leaks gravity/acceleration into
    velocity) and H (how an attitude error moves the predicted pixels)."""
    Rz, Ry, Rx = rot_z(yaw), _ry(pitch), _rx(roll)
    return Rz @ Ry @ _drx(roll), Rz @ _dry(pitch) @ Rx, _drz(yaw) @ Ry @ Rx


def rot_to_euler(R: np.ndarray) -> np.ndarray:
    """(3, 3) R_WB -> [roll, pitch, yaw] [rad], the inverse of euler_to_rot.
    roll, yaw in (-pi, pi], pitch in [-pi/2, pi/2].

    Used to initialise the state and to compare with the GT (quat_to_rot first)."""
    roll = np.arctan2(R[2, 1], R[2, 2])
    pitch = -np.arcsin(np.clip(R[2, 0], -1.0, 1.0))
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return np.array([roll, pitch, yaw])


def euler_rate_matrix(roll: float, pitch: float) -> np.ndarray:
    """E (3, 3): d[roll, pitch, yaw]/dt = E @ w_B, with w_B the body angular rate (gyro).

    The gyro measures body rates, not Euler-angle rates; E converts (E = I when level).
    Does not depend on yaw."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, tp = np.cos(pitch), np.tan(pitch)
    return np.array([
        [1.0, sr * tp, cr * tp],
        [0.0, cr, -sr],
        [0.0, sr / cp, cr / cp],
    ])


def euler_rate_matrix_derivatives(roll: float, pitch: float) -> tuple[np.ndarray, np.ndarray]:
    """dE/droll, dE/dpitch of euler_rate_matrix, each (3, 3). Used by the Jacobian F."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp, tp = np.cos(pitch), np.sin(pitch), np.tan(pitch)
    dE_droll = np.array([
        [0.0, cr * tp, -sr * tp],
        [0.0, -sr, -cr],
        [0.0, cr / cp, -sr / cp],
    ])
    dE_dpitch = np.array([
        [0.0, sr / cp**2, cr / cp**2],
        [0.0, 0.0, 0.0],
        [0.0, sr * sp / cp**2, cr * sp / cp**2],
    ])
    return dE_droll, dE_dpitch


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