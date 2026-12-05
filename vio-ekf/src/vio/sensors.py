"""Sensor models.

IMU (generated offline from ground truth):
- true specific force a_m = R^T (a_world - g) and angular rate w_m from GT
  (finite differences or spline derivatives; TODO: check which is accurate enough at GT rate)
- additive white noise (sigma_a, sigma_w) only, no bias (docs/notes/2026-12-05_planar_state.md);
  continuous-time densities discretised with the IMU rate: sigma = density / sqrt(dt)
- all 6 axes are written; the filter uses a_x and w_z

Camera (`synthetic` measurement source; projects CARLA landmarks along CARLA GT):
- pinhole projection of known 3D landmarks, Gaussian pixel noise
- visibility: in front of camera, inside image bounds, max range,
  optional occlusion check against depth image

TODO: implement; noise parameters from config/sensors/*.yaml.
"""
