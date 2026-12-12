"""IMU model: synthetic IMU measurements generated offline from ground truth.

CARLA's own IMU is not used (see sim_carla.py).
Measurements: a_x, a_y (specific force, body), w_z. No biases.

TODO: implement.
"""

import numpy as np

GRAVITY_W = np.array([0.0, 0.0, -9.81])


def angular_rate_from_gt(t: np.ndarray, q_WB: np.ndarray) -> np.ndarray: ...


def specific_force_from_gt(t: np.ndarray, v_W: np.ndarray, q_WB: np.ndarray) -> np.ndarray: ...


def generate_imu(
    t: np.ndarray,
    q_WB: np.ndarray,
    v_W: np.ndarray,
    gyro_noise_density: float,
    accel_noise_density: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]: ...
