"""Vision-only PnP baseline.

Per camera frame with >= 4 landmark observations: solve PnP (OpenCV, e.g.
SOLVEPNP_ITERATIVE with RANSAC) against the known map, then convert
camera pose to body pose with T_BS and keep x, y, psi (yaw). v is not observed
per frame (finite difference of positions, for plots only). Frames with too few
landmarks are gaps.

TODO: implement.
"""
