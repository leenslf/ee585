"""Main estimation loop.

Merge IMU and landmark streams by timestamp; predict at IMU rate, update at
camera rate (propagate to the measurement time first). Inputs: IMU, landmark
measurements, landmark map, calibration only -- ground truth is NOT read here
(except for the initial state when configured so).

Each run writes to results/<experiment>/<run-id>/: estimates, covariance
diagonals, innovations, and a copy of the resolved config.

TODO: implement.
"""
