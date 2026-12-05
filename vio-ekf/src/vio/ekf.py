"""EKF on the planar 4-state vehicle model. State layout: docs/state_definition.md.

State (4): x, y, psi (heading, rad, wrapped to (-pi, pi]), v (forward speed).
Inputs (2): IMU forward specific force a_m (body x) and yaw rate w_m (body z). No biases.

Planned pieces:
- predict: Euler step of x' = v cos psi, y' = v sin psi, psi' = w, v' = a;
  Jacobians F (4x4) and G (4x2); Q = diag(sigma_a^2, sigma_w^2) from the IMU noise
  densities and dt; P <- F P F^T + G Q G^T
- update (per landmark observation): lift to 3D pose (roll = pitch = 0, z = z0),
  predicted pixel, Jacobian H (2x4), innovation, Mahalanobis gating (chi^2, 2 dof),
  Joseph-form covariance update; wrap psi after the update
- keep P symmetric; log innovations and NIS for consistency checks

TODO: implement; derivations go in docs/derivations/.
"""
