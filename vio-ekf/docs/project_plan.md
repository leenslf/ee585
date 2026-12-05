# Project plan

| # | Milestone | Done when |
|---|---|---|
| 1 | Environment | HANDOFF checklist passes |
| 2 | Math core | `quaternion.py` tests pass; conventions fixed |
| 3 | CARLA recording | ≥ 2 trajectories recorded (GT, RGB, map) and shared |
| 4 | Measurement generation | IMU + projected landmarks from CARLA GT in ASL layout |
| 5 | Baselines | IMU-only and PnP run on a CARLA recording |
| 6 | ESKF | predict + update; Jacobians checked numerically |
| 7 | Consistency | Monte Carlo NEES/NIS inside χ² bounds |
| 8 | Front end | detections validated against segmentation |
| 9 | Evaluation | detected vs projected measurements, ESKF vs baselines (ATE/RPE) |
| 10 | Reports | interim, final, presentation |
