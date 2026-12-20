# Dataset format

One recording = one folder, EuRoC layout:

```
data/carla/<sequence>/mav0/
├── imu0/                         data.csv, sensor.yaml
├── cam0/                         data.csv, data/<t_ns>.png, sensor.yaml
├── state_groundtruth_estimate0/  data.csv
└── landmarks0/                   map.csv
```

Timestamps on disk are int64 nanoseconds; the loader converts them to seconds.
Header lines start with `#`.
Everything is in OUR world frame (right-handed, z up, `docs/conventions.md`), converted
from CARLA when recorded.

Each file below says what is on disk and what the loader turns it into. Every run
(EKF, vision-only, scripts) uses the loaded form.

## IMU: `imu0/data.csv`

On disk: `timestamp, w_x, w_y, w_z [rad/s], a_x, a_y, a_z [m/s²]`, one row per simulator
tick (200 Hz, same timestamps as the GT). Recorded from CARLA's `sensor.other.imu` at the
vehicle origin with CARLA's noise switched off, and converted to our body frame
(x fwd, y left, z up) before writing (`vio/imu.carla_to_body`). The accelerometer is
specific force (gravity included: ~+9.81 on z at rest). `sensor.yaml` has `rate_hz` and
`T_BS` (identity). Check a new recording with `scripts/check_carla_imu.py`.

Loaded as (clean, as on disk):
- `t_imu` (N,): IMU times [s]
- `gyro` (N, 3), `accel` (N, 3)

Noise and bias are NOT on disk: each run adds them with `vio/imu.add_imu_noise`
(densities and biases from `config/sensors/*.yaml`, rng seeded per Monte Carlo run).

## Camera: `cam0/data.csv`, `cam0/sensor.yaml`

On disk: `timestamp, filename`; images in `cam0/data/`. `sensor.yaml` has
`intrinsics [fu, fv, cu, cv]`, `resolution` and `T_BS` (camera pose in body, 4×4).

Loaded as:
- `t_cam` (N,): camera times [s]
- `images` (N,): image paths, in the order of `t_cam` (read as RGB; OpenCV gives BGR)
- `camera`: dict with
  - `K = [[fu, 0, cu], [0, fv, cv], [0, 0, 1]]`
  - `R_BC, t_BC` from `T_BS`. The camera frame is x right, y down, z forward, so `R_BC`
    is not the identity even for a forward-facing camera.
  - `width, height` from `resolution`; `max_range_m` from the sensor config

## Ground truth: `state_groundtruth_estimate0/data.csv`

On disk (full 3D): `timestamp, p_x, p_y, p_z [m], q_w, q_x, q_y, q_z, v_x, v_y, v_z [m/s]`
(EuRoC column names: `p_RS_R_*`, `q_RS_*`, `v_RS_R_*`; bias columns are written as 0).

Loaded as, at each camera time:
- `R_WB` (N, 3, 3): `quaternion.quat_to_rot(q)`
- `t_WB` (N, 3): position [m]

Used only for metrics and initialisation (`pose0 = (x, y, psi)` at `t_cam[0]`, body
height `z0`), never as an estimator input.

## Landmarks: `landmarks0/map.csv`

On disk: all landmarks, fixed for the whole recording, no timestamps.

| Column | Meaning |
|---|---|
| `id` | integer, unique in the recording. VERIFY: CARLA's id or our own index |
| `x, y, z` | position in the world frame [m] |
| `class` | `TrafficLight`, `TrafficSigns` or `Poles` |

Loaded as:
- `landmark_map`: `{id: [x, y, z]}`
- `landmark_class`: `{id: class}`
