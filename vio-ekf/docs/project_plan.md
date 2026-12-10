# Project plan

| # | Milestone | Done when |
|---|---|---|
| 1 | Environment | HANDOFF checklist passes |
| 2 | Math core | `quaternion.py` implemented and checked (angle wrap, yaw extraction, CARLA conversion); conventions fixed |
| 3 | CARLA recording | ≥ 2 trajectories recorded (GT, RGB, map) and shared |
| 4 | Measurement generation | IMU + projected landmarks from CARLA GT in ASL layout |
| 5 | Baselines | IMU-only dead reckoning (6-state model) and PnP run on a CARLA recording |
| 6 | EKF (x, y, ψ, vx, vy, ω) | predict + update; F, G, H checked numerically |
| 7 | Consistency | Monte Carlo NEES/NIS inside χ² bounds |
| 9 | Evaluation | detected vs projected measurements, EKF vs baselines (ATE/RPE) |
| 10 | Reports | interim, final, presentation |
