"""IMU: CARLA's sensor.other.imu, recorded clean; noise is added per run here.

Recording (sim_carla.py): the IMU sits at the vehicle origin (IMU frame == body frame B,
same point as the GT pose), reports every tick (200 Hz), with all CARLA noise attributes
set to 0. carla_to_body converts each sample to our frame before it is written to
imu0/data.csv, so everything on disk is already in B (x forward, y left, z up).

Per run (add_imu_noise): measurements used by the filters are
    gyro   w_m = w + b_g + n_g        [rad/s]
    accel  f_m = f + b_a + n_a        [m/s^2]   specific force, as read by CARLA
    n_g, n_a  white Gaussian, per-sample std = density * sqrt(rate_hz)
    b_g, b_a  constant per axis for the whole run (simulated, NOT estimated)
The rng is seeded per Monte Carlo run, so one recording gives many noise realisations.
"""

import numpy as np


def carla_to_body(
    gyro_carla: np.ndarray, accel_carla: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """CARLA IMU sample(s) (left-handed: x fwd, y right, z up) -> our body frame B.

    Args:
        gyro_carla:  (3,) or (N, 3) CARLA gyroscope [rad/s].
        accel_carla: (3,) or (N, 3) CARLA accelerometer [m/s^2].

    Returns:
        gyro (.., 3), accel (.., 3) in B (x fwd, y left, z up).

    Flipping y (docs/conventions.md) maps a vector (x, y, z) -> (x, -y, z). An angular
    rate is an axial vector, so the mirror also reverses its sense: (x, y, z) -> (-x, y, -z),
    i.e. roll and yaw rates change sign and pitch rate keeps it, as with the angles.
    Verify on a recording with scripts/check_carla_imu.py.
    """
    gyro = np.asarray(gyro_carla, dtype=float) * np.array([-1.0, 1.0, -1.0])
    accel = np.asarray(accel_carla, dtype=float) * np.array([1.0, -1.0, 1.0])
    return gyro, accel


def add_imu_noise(
    gyro: np.ndarray, accel: np.ndarray, imu_cfg: dict, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Add white noise and a constant bias to clean IMU samples.

    Args:
        gyro:    (N, 3) clean gyroscope [rad/s] (imu0/data.csv, loaded by dataset.py).
        accel:   (N, 3) clean accelerometer [m/s^2].
        imu_cfg: `imu` block of config/sensors/*.yaml: rate_hz, gyroscope_noise_density,
                 accelerometer_noise_density, gyroscope_bias (3,), accelerometer_bias (3,).
                 Missing biases count as zero.
        rng:     seeded by the caller (one seed per Monte Carlo run).

    Returns:
        noisy gyro (N, 3), noisy accel (N, 3).
    """
    gyro = np.asarray(gyro, dtype=float)
    accel = np.asarray(accel, dtype=float)
    sqrt_rate = np.sqrt(float(imu_cfg["rate_hz"]))
    sigma_g = float(imu_cfg["gyroscope_noise_density"]) * sqrt_rate
    sigma_a = float(imu_cfg["accelerometer_noise_density"]) * sqrt_rate
    b_g = np.asarray(imu_cfg.get("gyroscope_bias", np.zeros(3)), dtype=float)
    b_a = np.asarray(imu_cfg.get("accelerometer_bias", np.zeros(3)), dtype=float)

    gyro_m = gyro + b_g + rng.normal(0.0, sigma_g, size=gyro.shape)
    accel_m = accel + b_a + rng.normal(0.0, sigma_a, size=accel.shape)
    return gyro_m, accel_m
