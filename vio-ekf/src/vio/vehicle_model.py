"""Vehicle model: the 9-state and its IMU-driven process model (docs/state_definition.md).

State x: p (3) [m], v (3) [m/s] in W; roll, pitch, yaw [rad], R_WB = Rz Ry Rx.
Input u: one IMU sample [w (3), f (3)], body frame.
Used by ekf.py (predict) and imu_only.py (dead reckoning).
"""

import numpy as np

from .quaternion import (
    euler_rate_matrix, euler_rate_matrix_derivatives, euler_to_rot, euler_to_rot_derivatives,
    quat_to_rot, rot_to_euler,
)

# ---------------------------------------------------------------- state layout

PX, PY, PZ, VX, VY, VZ, ROLL, PITCH, YAW = range(9)
POS, VEL, ATT = slice(0, 3), slice(3, 6), slice(6, 9)
N_STATES = 9
N_NOISE = 6            # [n_g (3), n_a (3)]

# Gravity in W. CARLA's accelerometer is expected to include gravity (reads +9.81 on z at
# rest); if scripts/check_carla_imu.py shows ~0 instead, set this to zero.
GRAVITY_W = np.array([0.0, 0.0, -9.81])


def _wrap(a: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(a), np.cos(a))


# ---------------------------------------------------------------- process model

def process_model(x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
    """f: propagate the state over one IMU step, noise-free.

    Args:
        x:  (9,) state at t.
        u:  (6,) IMU sample [w (3) rad/s, f (3) m/s^2], body frame.
        dt: step length [s].

    Returns:
        (9,) state at t + dt, angles wrapped to (-pi, pi].
    """
    x = np.asarray(x, dtype=float)
    w, f = u[:3], u[3:]
    roll, pitch, yaw = x[ATT]
    R = euler_to_rot(roll, pitch, yaw)

    x_new = np.empty(N_STATES)
    x_new[POS] = x[POS] + x[VEL] * dt
    x_new[VEL] = x[VEL] + (R @ f + GRAVITY_W) * dt
    x_new[ATT] = _wrap(x[ATT] + euler_rate_matrix(roll, pitch) @ w * dt)
    return x_new


def process_jacobians(x: np.ndarray, u: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Jacobians of process_model, evaluated at (x, u).

    Args:
        x, u, dt: as in process_model.

    Returns:
        F: (9, 9) df/dx. Non-identity blocks:
           dp/dv              = I dt
           dv/d(angles)       = [dR/droll f, dR/dpitch f, dR/dyaw f] dt   (tilt error leaks
                                                                          gravity into v)
           dangles/d(roll, pitch) += [dE/droll w, dE/dpitch w] dt
        G: (9, 6) df/du = df/dn, columns ordered like n = [n_g, n_a]:
           dangles/dn_g = E dt,   dv/dn_a = R dt
    """
    w, f = u[:3], u[3:]
    roll, pitch, yaw = x[ATT]
    R = euler_to_rot(roll, pitch, yaw)
    E = euler_rate_matrix(roll, pitch)
    dR = euler_to_rot_derivatives(roll, pitch, yaw)
    dE_droll, dE_dpitch = euler_rate_matrix_derivatives(roll, pitch)

    F = np.eye(N_STATES)
    F[POS, VEL] = np.eye(3) * dt
    F[VEL, ATT] = np.column_stack([dRi @ f for dRi in dR]) * dt
    F[ATT, ROLL] += dE_droll @ w * dt
    F[ATT, PITCH] += dE_dpitch @ w * dt

    G = np.zeros((N_STATES, N_NOISE))
    G[ATT, 0:3] = E * dt
    G[VEL, 3:6] = R * dt
    return F, G


def process_noise(dt: float, imu_cfg: dict, scale: float = 1.0) -> np.ndarray:
    """Q_d (6, 6): covariance of the IMU sample noise n = [n_g, n_a] over one step.

    Args:
        dt:      step length [s].
        imu_cfg: `imu` block of config/sensors/*.yaml (gyroscope_noise_density,
                 accelerometer_noise_density).
        scale:   noise_scale.imu from ekf_default.yaml: multiplies the std, to absorb the
                 unmodelled bias and CARLA's own noise.

    Returns:
        diag(sigma_g^2 I3, sigma_a^2 I3), sigma = scale * density / sqrt(dt).
        (With G = R dt this gives a velocity variance of density^2 dt per step: a random walk.)
    """
    sigma_g = scale * float(imu_cfg["gyroscope_noise_density"]) / np.sqrt(dt)
    sigma_a = scale * float(imu_cfg["accelerometer_noise_density"]) / np.sqrt(dt)
    return np.diag([sigma_g**2] * 3 + [sigma_a**2] * 3)


# ---------------------------------------------------------------- conversions

def state_from_gt(p_W: np.ndarray, v_W: np.ndarray, q_WB: np.ndarray) -> np.ndarray:
    """(9,) state from one GT sample: position (3,), velocity (3,) in W, q_WB [w, x, y, z].
    Used for the initial state and for the GT state in the evaluation."""
    angles = rot_to_euler(quat_to_rot(q_WB))
    return np.concatenate([np.asarray(p_W, dtype=float), np.asarray(v_W, dtype=float), angles])


def pose_from_state(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Body pose (R_WB (3, 3), t_WB (3,)) from the state, for the camera model
    (camera.world_to_camera, camera.visible_landmarks)."""
    return euler_to_rot(*x[ATT]), np.asarray(x[POS], dtype=float)
