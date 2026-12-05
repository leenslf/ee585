"""IMU-only dead-reckoning baseline.

Integrates the same 4-state process model as ekf.py (x, y, psi, v from a_x and w_z;
no updates), from the GT initial state. Shows unbounded drift; used as a lower bound
in comparisons.

TODO: implement (reuse the prediction step from ekf.py).
"""
