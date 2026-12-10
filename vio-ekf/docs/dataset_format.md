# Dataset format (EuRoC ASL layout)

```
data/<source>/<sequence>/mav0/
├── imu0/              data.csv, sensor.yaml
├── cam0/              data.csv, data/<t_ns>.png, sensor.yaml
├── depth0/            (optional, ours) same layout as cam0, 16-bit PNG in mm
├── seg0/              (optional, ours) same layout as cam0, instance segmentation
├── state_groundtruth_estimate0/  data.csv
└── landmarks0/        (ours) map.csv, data.csv
```
`<source>` ∈ `carla`, `euroc`, `tumvi`. All our trajectories are CARLA recordings.

## Columns
All timestamps: int64 nanoseconds. Header lines start with `#`.

- `imu0/data.csv`: `#timestamp [ns], w_RS_S_x [rad s^-1], w_RS_S_y, w_RS_S_z, a_RS_S_x [m s^-2], a_RS_S_y, a_RS_S_z`
  (all 6 axes written; the filter reads `a_RS_S_x`, `a_RS_S_y` and `w_RS_S_z`)
- `cam0/data.csv`: `#timestamp [ns], filename`
- `state_groundtruth_estimate0/data.csv`: `#timestamp, p_RS_R_x [m], p_RS_R_y, p_RS_R_z, q_RS_w [], q_RS_x, q_RS_y, q_RS_z, v_RS_R_x [m s^-1], v_RS_R_y, v_RS_R_z, b_w_RS_S_x [rad s^-1], b_w_RS_S_y, b_w_RS_S_z, b_a_RS_S_x [m s^-2], b_a_RS_S_y, b_a_RS_S_z`
  (full 3D truth; bias columns are 0 because no bias is simulated. The 6-state truth
  x, y, ψ, vx, vy, ω is derived from it as in `docs/state_definition.md`)
- `landmarks0/map.csv` (ours): `id, x [m], y [m], z [m], class`
- `landmarks0/data.csv` (ours): `#timestamp [ns], landmark_id, u [px], v [px]`;
  a `source` field (`detected` = front end on CARLA images, `synthetic` = projection of
  CARLA landmarks + pixel noise) is recorded in `landmarks0/sensor.yaml`.

VERIFY: EuRoC header spellings above against a downloaded sequence; TUM-VI uses
`mocap0/` instead of `state_groundtruth_estimate0/` and has no velocity/bias columns.

## sensor.yaml
EuRoC style: `T_BS` (4×4 row-major, `data:` list), `rate_hz`, camera `intrinsics
[fu, fv, cu, cv]`, `resolution`, `distortion_model`, IMU noise densities.

## Rules
Ground truth is read only by `metrics.py` (and optional initialisation). CARLA sequences store the RNG seed in `landmarks0/sensor.yaml` and `imu0/sensor.yaml`.
