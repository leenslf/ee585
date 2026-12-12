"""EKF on the planar 6-state vehicle model. State layout: docs/state_definition.md.

State (6): x, y, psi (heading, rad, wrapped to (-pi, pi]), vx, vy (body-frame forward
and lateral speed), w (yaw rate). 

IMU: a_x, a_y (specific force, body), w_z. No biases.

Layout (signatures only, TODO: implement; derivations go in docs/derivations/):

1. init      state and covariance from GT + config sigmas
2. predict   IMU propagation. NOT DESIGNED YET: how the IMU enters
             (inputs vs updates), the w model, F, G, Q are OPEN (docs/state_definition.md)
3. update    camera: one call per frame, all matched landmarks stacked
4. run       the loop: predict at IMU rate, associate + update at camera rate

Camera update, per landmark: lift to 3D pose (roll = pitch = 0, z = z0), predicted pixel,
H (2x6; zero in the vx, vy, w columns), innovation, Mahalanobis gate (chi^2, 2 dof),
Joseph-form covariance update, wrap psi after the update, keep P symmetric.
"""

import numpy as np


# ---------------------------------------------------------------- 1. init

# Initial state (6,) and covariance (6, 6) diagonal from the config sigmas
# (ekf_default.yaml init.sigma).
def init_state(x0: np.ndarray, sigma: dict[str, float]) -> tuple[np.ndarray, np.ndarray]: ...


# ---------------------------------------------------------------- 2. predict (IMU, OPEN)

# Propagate x, P over dt with one IMU sample. Signature is a placeholder until the IMU
# design is decided; under option B in docs/state_definition.md the IMU would instead
# become an update and this would take no imu argument.
def predict(
    x: np.ndarray, P: np.ndarray, imu: np.ndarray, dt: float, Q: np.ndarray
) -> tuple[np.ndarray, np.ndarray]: ...


# ---------------------------------------------------------------- 3. camera update

def pinhole_jacobian(p_C: np.ndarray, K: np.ndarray) -> np.ndarray:
    x, y, z = p_C
    fx, fy = K[0, 0], K[1, 1]
    return np.array([
        [fx / z, 0.0, -fx * x / z**2],
        [0.0, fy / z, -fy * y / z**2],
    ])


# Predicted pixel (2,) and Jacobian H (2, 6) of one landmark l_W seen from state x.
# Reuses the camera model in camera.py (and quaternion.lift_planar_pose) for the projection.
def predict_pixel(
    x: np.ndarray, l_W: np.ndarray, K: np.ndarray, R_BC: np.ndarray, t_BC: np.ndarray, z0: float
) -> tuple[np.ndarray, np.ndarray]: ...


# One camera frame: matched ids (J,), pixels uv (J, 2) -> updated x, P. Gates each
# observation (chi^2, 2 dof) and drops outliers before stacking. Also returns the NIS
# of the accepted observations for consistency plots.
def update_camera(
    x: np.ndarray,
    P: np.ndarray,
    ids: np.ndarray,
    uv: np.ndarray,
    landmark_map: dict[int, np.ndarray],
    K: np.ndarray,
    R_BC: np.ndarray,
    t_BC: np.ndarray,
    z0: float,
    sigma_px: float,
    gate_chi2: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


# ---------------------------------------------------------------- 4. run

# Full trajectory. Per camera frame: predict up to the frame time, then detect +
# associate using the EKF prediction (camera.associate with S_pred = H P H^T + R),
# then update_camera on the matched detections. Returns t (N,), states (N, 6) and
# covariances (N, 6, 6) at every step.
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...
