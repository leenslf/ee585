"""EKF on the planar 6-state model. State and process model: vehicle_model.py.

1. init                 x0, P0
2. measurement model    h(x), H for one landmark pixel
3. generic EKF steps    predict, gate, update
4. sensor updates       camera, IMU (build nu, H, R, call update)
5. run                  the loop

important note: none of this is set in stone. it was arbitrarily AI genrated and not proof read yet. 
"""

import numpy as np

from vio.camera import project_pinhole, projection_jacobian, world_to_camera
from vio.quaternion import lift_planar_pose, wrap_angle
from vio.vehicle_model import N_STATES, PSI, X, Y, process_jacobians, process_model, process_noise


# ---------------------------------------------------------------- 1. init

SIGMA_KEYS = ("x", "y", "psi_deg", "vx", "vy", "w_deg_s")


def init_state(x0: np.ndarray, sigma: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Initial state (psi wrapped) and diagonal P from ekf_default.yaml init.sigma."""
    x0 = np.asarray(x0, dtype=float)
    if x0.shape != (N_STATES,):
        raise ValueError(f"x0 must have shape ({N_STATES},), got {x0.shape}")
    missing = [k for k in SIGMA_KEYS if k not in sigma]
    if missing:
        raise KeyError(f"init.sigma is missing {missing}")

    std = np.array([
        sigma["x"],
        sigma["y"],
        np.deg2rad(sigma["psi_deg"]),
        sigma["vx"],
        sigma["vy"],
        np.deg2rad(sigma["w_deg_s"]),
    ], dtype=float)
    if np.any(std <= 0):
        raise ValueError("init sigmas must be positive (P must be positive definite)")

    x = x0.copy()
    x[PSI] = wrap_angle(x[PSI])
    return x, np.diag(std**2)


# ---------------------------------------------------------------- 2. measurement model (camera)

def _landmark_in_camera(x: np.ndarray, l_W: np.ndarray, camera: dict, z0: float) -> np.ndarray:
    """l_C (3,): landmark in the camera frame, seen from the planar pose in x."""
    R_WB, t_WB = lift_planar_pose(x[[X, Y, PSI]], z0)
    return world_to_camera(np.atleast_2d(l_W), R_WB, t_WB, camera["R_BC"], camera["t_BC"])[0]


def measurement_model(x: np.ndarray, l_W: np.ndarray, camera: dict, z0: float) -> np.ndarray:
    """h(x): predicted pixel (2,) of landmark l_W (lift pose, world_to_camera, project_pinhole).
    NaN if the landmark is behind the camera."""
    l_C = _landmark_in_camera(x, l_W, camera, z0)
    return project_pinhole(l_C[None, :], camera["K"])[0]


def measurement_jacobian(x: np.ndarray, l_W: np.ndarray, camera: dict, z0: float) -> np.ndarray:
    """H (2, 6) = projection_jacobian @ d l_C / d(x, y, psi); zero in vx, vy, w columns.

    l_C = R_BC^T (R_z(psi)^T (l_W - p) - t_BC),  p = [x, y, z0]:
        d l_C / d(x, y) = -R_BC^T R_z(psi)^T [e_x e_y]
        d l_C / d psi   =  R_BC^T (d R_z(psi)^T / d psi) (l_W - p)
    Only valid for landmarks in front of the camera (l_C z > 0).
    """
    R_BC = camera["R_BC"]
    psi = x[PSI]
    c, s = np.cos(psi), np.sin(psi)
    Rt = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])          # R_z(psi)^T
    dRt = np.array([[-s, c, 0.0], [-c, -s, 0.0], [0.0, 0.0, 0.0]])       # d R_z(psi)^T / d psi
    d = np.asarray(l_W, dtype=float) - np.array([x[X], x[Y], z0])

    dlC = np.zeros((3, N_STATES))
    dlC[:, [X, Y]] = -R_BC.T @ Rt[:, :2]
    dlC[:, PSI] = R_BC.T @ dRt @ d

    l_C = _landmark_in_camera(x, l_W, camera, z0)
    return projection_jacobian(l_C, camera["K"]) @ dlC


# ---------------------------------------------------------------- 3. generic EKF steps

def predict(
    x: np.ndarray, P: np.ndarray, u: np.ndarray | None, dt: float, cfg: dict
) -> tuple[np.ndarray, np.ndarray]:
    """x <- f(x, u, dt), P <- F P F^T + G Q_d G^T (all from vehicle_model).
    Jacobians are evaluated at the prior x."""
    F, G = process_jacobians(x, u, dt)
    Q_d = process_noise(dt, cfg)
    x_new = np.array(process_model(x, u, dt), dtype=float)
    x_new[PSI] = wrap_angle(x_new[PSI])
    P_new = F @ P @ F.T + G @ Q_d @ G.T
    return x_new, 0.5 * (P_new + P_new.T)


def mahalanobis_gate(nu: np.ndarray, S: np.ndarray, threshold: float) -> tuple[float, bool]:
    """d2 = nu^T S^-1 nu, and whether d2 < threshold (chi^2 quantile)."""
    d2 = float(nu @ np.linalg.solve(S, nu))
    return d2, d2 < threshold


def update(
    x: np.ndarray, P: np.ndarray, nu: np.ndarray, H: np.ndarray, R: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Kalman update with Joseph-form P; wraps psi, keeps P symmetric."""
    S = H @ P @ H.T + R
    K = np.linalg.solve(S, H @ P).T              # K = P H^T S^-1 (S, P symmetric)
    x_new = x + K @ nu
    x_new[PSI] = wrap_angle(x_new[PSI])
    I_KH = np.eye(len(x)) - K @ H
    P_new = I_KH @ P @ I_KH.T + K @ R @ K.T
    return x_new, 0.5 * (P_new + P_new.T)


def chi2_2dof_threshold(prob: float) -> float:
    """chi^2 quantile for 2 dof (one pixel): CDF = 1 - exp(-d2/2), so d2 = -2 ln(1 - prob).
    0.99 -> 9.21, 0.95 -> 5.99."""
    return float(-2.0 * np.log(1.0 - prob))


# ---------------------------------------------------------------- 4. sensor updates

def camera_update(
    x: np.ndarray,
    P: np.ndarray,
    ids: np.ndarray,
    uv: np.ndarray,
    landmark_map: dict[int, np.ndarray],
    camera: dict,
    z0: float,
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
        z_hat = measurement_model(x, l_W, camera, z0)
        if not np.all(np.isfinite(z_hat)):          # behind the camera
            continue
        H_j = measurement_jacobian(x, l_W, camera, z0)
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


def imu_update(
    x: np.ndarray, P: np.ndarray, imu: np.ndarray, cfg: dict
) -> tuple[np.ndarray, np.ndarray]:
    """IMU update. OPEN: gyro only (option A) or a_x, a_y, w_z (option B)."""
    raise NotImplementedError("IMU update is OPEN: IMU as input (A) or update (B)")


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
    z0: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict at IMU rate; per frame detect, associate (S_pred), camera_update.
    Returns t (T,), states (T, 6), covariances (T, 6, 6)."""
    raise NotImplementedError
