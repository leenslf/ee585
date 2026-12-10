"""IMU-only dead-reckoning baseline.

Integrates the same 6-state process model as ekf.py (x, y, psi, vx, vy, w) with no camera
updates, from the GT initial state. Shows unbounded drift; used as a lower bound in comparisons.
What exactly is integrated depends on how the IMU enters the filter
(OPEN, docs/state_definition.md).

TODO: implement (reuse the prediction step from ekf.py).
"""
