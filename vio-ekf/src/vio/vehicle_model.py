"""Planar vehicle model: the filter state and how it evolves (the process model).

Knows the state and its dynamics; knows nothing about P, sensors or the filter.
Used by ekf.py (predict) and imu_only.py (dead reckoning). Full definition and
assumptions: docs/state_definition.md.

State x (6), indices below:
    x, y   position of B on the ground plane              [m]      frame W
    psi    heading from world x, CCW, wrapped (-pi, pi]   [rad]    frame W
    vx     forward speed (body x)                          [m/s]    frame B
    vy     lateral speed (body y, left positive)           [m/s]    frame B
    w      yaw rate (body z)                               [rad/s]  frame B

Continuous-time kinematics (flat ground, body-frame velocity), shared by every design:
    x_dot   = vx cos(psi) - vy sin(psi)
    y_dot   = vx sin(psi) + vy cos(psi)
    psi_dot = w
    vx_dot  = a_x + w vy          a_x, a_y: specific force in B (no gravity on flat ground)
    vy_dot  = a_y - w vx          the +-w v terms: velocity expressed in a rotating frame

OPEN (docs/state_definition.md, to decide with the IMU owner): how the IMU enters.
    A. u = (a_x, a_y) as inputs; w a random walk; w_z used as an update (ekf.imu_update).
    B. no inputs (u = None): constant-velocity / turn-rate model; a_x, a_y, w_z all updates.
The choice fixes: the w_dot model, what u is, the noise vector n (and so G and Q_d), and
the discretisation. Everything that depends on it is in this file and is a stub until then.
important note: none of this is set in stone. it was arbitrarily AI genrated and not proof read yet. 
"""

import numpy as np

# ---------------------------------------------------------------- state layout

X, Y, PSI, VX, VY, W = range(6)
N_STATES = 6


# ---------------------------------------------------------------- process model (OPEN)

def process_model(x: np.ndarray, u: np.ndarray | None, dt: float) -> np.ndarray:
    """f: propagate the state over one step, noise-free.

    Args:
        x:  (6,) state at t.
        u:  IMU input over the step: (2,) (a_x, a_y) [m/s^2] under A, None under B.
        dt: step length [s] (IMU period, or the remainder up to a camera time).

    Returns:
        (6,) state at t + dt, psi wrapped to (-pi, pi].
    """
    raise NotImplementedError("process model is OPEN: IMU as input (A) or update (B)")


def process_jacobians(
    x: np.ndarray, u: np.ndarray | None, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    """Jacobians of the discrete process model, evaluated at (x, u).

    Args:
        x, u, dt: as in process_model.

    Returns:
        F: (6, 6) d f / d x.
        G: (6, n_w) d f / d n, where n is the process-noise vector (its contents and
           size n_w depend on the IMU design).
    """
    raise NotImplementedError("process model is OPEN: IMU as input (A) or update (B)")


def process_noise(dt: float, cfg: dict) -> np.ndarray:
    """Q_d: covariance of the discrete process noise n over one step.

    Args:
        dt:  step length [s].
        cfg: noise parameters: IMU densities (config/sensors/*.yaml, sigma = density /
             sqrt(dt)) and the model's own random-walk densities (ekf_default.yaml).

    Returns:
        (n_w, n_w) covariance, matching the columns of G.
    """
    raise NotImplementedError("process model is OPEN: IMU as input (A) or update (B)")
