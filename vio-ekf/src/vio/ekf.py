"""EKF on the 9-state model (docs/state_definition.md). State and process model: vehicle_model.py.
The IMU drives predict; the camera is the only update.

1. init                 x0, P0
2. measurement model    h(x), H for one landmark pixel
3. generic EKF steps    predict, gate, update
4. sensor update        camera (build nu, H, R, call update)
5. run                  the loop

important note: none of this is set in stone. it was arbitrarily AI genrated and not proof read yet. 
"""

import numpy as np

from vio.camera import project_pinhole, projection_jacobian, world_to_camera
from vio.quaternion import euler_to_rot_derivatives
from vio.vehicle_model import (
    ATT, N_STATES, POS, pose_from_state, process_jacobians, process_model, process_noise,
)


def _wrap_angles(x: np.ndarray) -> np.ndarray:
    """Copy of x with roll, pitch, yaw wrapped to (-pi, pi]."""
    x = np.array(x, dtype=float)
    x[ATT] = np.arctan2(np.sin(x[ATT]), np.cos(x[ATT]))
    return x


# ---------------------------------------------------------------- 1. init

SIGMA_KEYS = ("p", "v", "roll_deg", "pitch_deg", "yaw_deg")


def init_state(x0: np.ndarray, sigma: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Initial state (angles wrapped) and diagonal P from ekf_default.yaml init.sigma.
    p, v: one std for all three axes."""
    x0 = np.asarray(x0, dtype=float)
    if x0.shape != (N_STATES,):
        raise ValueError(f"x0 must have shape ({N_STATES},), got {x0.shape}")
    missing = [k for k in SIGMA_KEYS if k not in sigma]
    if missing:
        raise KeyError(f"init.sigma is missing {missing}")

    std = np.array([
        *[sigma["p"]] * 3,
        *[sigma["v"]] * 3,
        np.deg2rad(sigma["roll_deg"]),
        np.deg2rad(sigma["pitch_deg"]),
        np.deg2rad(sigma["yaw_deg"]),
    ], dtype=float)
    if np.any(std <= 0):
        raise ValueError("init sigmas must be positive (P must be positive definite)")

    return _wrap_angles(x0), np.diag(std**2)


# ---------------------------------------------------------------- 2. measurement model (camera)

def _landmark_in_camera(x: np.ndarray, l_W: np.ndarray, camera: dict) -> np.ndarray:
    """l_C (3,): landmark in the camera frame, seen from the pose in x."""
    R_WB, t_WB = pose_from_state(x)
    return world_to_camera(np.atleast_2d(l_W), R_WB, t_WB, camera["R_BC"], camera["t_BC"])[0]


def measurement_model(x: np.ndarray, l_W: np.ndarray, camera: dict) -> np.ndarray:
    """h(x): predicted pixel (2,) of landmark l_W (world_to_camera, project_pinhole).
    NaN if the landmark is behind the camera."""
    l_C = _landmark_in_camera(x, l_W, camera)
    return project_pinhole(l_C[None, :], camera["K"])[0]


def measurement_jacobian(x: np.ndarray, l_W: np.ndarray, camera: dict) -> np.ndarray:
    """H (2, 9) = projection_jacobian @ d l_C / dx; zero in the velocity columns.

    l_C = R_BC^T (R_WB^T (l_W - p) - t_BC):
        d l_C / d p     = -R_BC^T R_WB^T
        d l_C / d angle =  R_BC^T (dR_WB / d angle)^T (l_W - p)   for roll, pitch, yaw
    Only valid for landmarks in front of the camera (l_C z > 0).
    """
    R_BC = camera["R_BC"]
    R_WB, p = pose_from_state(x)
    d = np.asarray(l_W, dtype=float) - p

    dlC = np.zeros((3, N_STATES))
    dlC[:, POS] = -R_BC.T @ R_WB.T
    dlC[:, ATT] = np.column_stack([R_BC.T @ dR.T @ d for dR in euler_to_rot_derivatives(*x[ATT])])

    l_C = _landmark_in_camera(x, l_W, camera)
    return projection_jacobian(l_C, camera["K"]) @ dlC


# ---------------------------------------------------------------- 3. generic EKF steps

def predict(
    x: np.ndarray, P: np.ndarray, u: np.ndarray, dt: float, imu_cfg: dict, noise_scale: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """x <- f(x, u, dt), P <- F P F^T + G Q_d G^T (all from vehicle_model).
    u: one IMU sample [w (3), f (3)]. imu_cfg: `imu` block of the sensor config;
    noise_scale: noise_scale.imu. Jacobians are evaluated at the prior x."""
    F, G = process_jacobians(x, u, dt)
    Q_d = process_noise(dt, imu_cfg, noise_scale)
    x_new = process_model(x, u, dt)                 # angles already wrapped
    P_new = F @ P @ F.T + G @ Q_d @ G.T
    return x_new, 0.5 * (P_new + P_new.T)


def mahalanobis_gate(nu: np.ndarray, S: np.ndarray, threshold: float) -> tuple[float, bool]:
    """d2 = nu^T S^-1 nu, and whether d2 < threshold (chi^2 quantile)."""
    d2 = float(nu @ np.linalg.solve(S, nu))
    return d2, d2 < threshold


def update(
    x: np.ndarray, P: np.ndarray, nu: np.ndarray, H: np.ndarray, R: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Kalman update with Joseph-form P; wraps the angles, keeps P symmetric."""
    S = H @ P @ H.T + R
    K = np.linalg.solve(S, H @ P).T              # K = P H^T S^-1 (S, P symmetric)
    x_new = _wrap_angles(x + K @ nu)
    I_KH = np.eye(len(x)) - K @ H
    P_new = I_KH @ P @ I_KH.T + K @ R @ K.T
    return x_new, 0.5 * (P_new + P_new.T)


def chi2_2dof_threshold(prob: float) -> float:
    """chi^2 quantile for 2 dof (one pixel): CDF = 1 - exp(-d2/2), so d2 = -2 ln(1 - prob).
    0.99 -> 9.21, 0.95 -> 5.99."""
    return float(-2.0 * np.log(1.0 - prob))


# ---------------------------------------------------------------- 4. sensor update

def camera_update(
    x: np.ndarray,
    P: np.ndarray,
    ids: np.ndarray,
    uv: np.ndarray,
    landmark_map: dict[int, np.ndarray],
    camera: dict,
    sigma_px: float,
    cfg: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One frame: gate each landmark, stack the accepted ones, update. Returns x, P, NIS.
    Gating uses the prior P for every landmark. NIS is empty if the update is skipped."""
    gating = cfg["update"]["gating"]
    threshold = chi2_2dof_threshold(gating["chi2_prob"]) if gating["enabled"] else np.inf
    R_j = sigma_px**2 * np.eye(2)

    nus, Hs, nis = [], [], []
    for lm_id, z in zip(ids, uv):
        l_W = landmark_map[int(lm_id)]
        z_hat = measurement_model(x, l_W, camera)
        if not np.all(np.isfinite(z_hat)):          # behind the camera
            continue
        H_j = measurement_jacobian(x, l_W, camera)
        nu_j = np.asarray(z, dtype=float) - z_hat
        d2, ok = mahalanobis_gate(nu_j, H_j @ P @ H_j.T + R_j, threshold)
        if ok:
            nus.append(nu_j)
            Hs.append(H_j)
            nis.append(d2)

    if len(nus) < max(1, cfg["update"]["min_landmarks_per_frame"]):
        return x, P, np.empty(0)

    nu = np.concatenate(nus)
    H = np.vstack(Hs)
    R = sigma_px**2 * np.eye(len(nu))
    x, P = update(x, P, nu, H, R)
    return x, P, np.array(nis)


# ---------------------------------------------------------------- 5. run

def run_ekf(
    t_imu: np.ndarray,
    imu: np.ndarray,
    t_cam: np.ndarray,
    images,
    landmark_map: dict[int, np.ndarray],
    landmark_class: dict[int, str],
    camera: dict,
    cfg: dict,
    x0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict at IMU rate (imu: (N, 6) [w, f]); per frame detect, associate (S_pred),
    camera_update. Returns t (T,), states (T, 9), covariances (T, 9, 9). TODO."""
    raise NotImplementedError
