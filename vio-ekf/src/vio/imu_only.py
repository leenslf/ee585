"""IMU-only strapdown dead-reckoning baseline.

Integrates the same nominal-state kinematics as ekf.py (no updates), from the
GT initial state. Shows unbounded drift; used as a lower bound in comparisons.

TODO: implement (reuse the nominal propagation from ekf.py).
"""
