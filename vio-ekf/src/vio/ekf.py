"""EKF on the planar 6-state vehicle model. State layout: docs/state_definition.md.

State (6): x, y, psi (heading, rad, wrapped to (-pi, pi]), vx, vy (body-frame forward
and lateral speed), w (yaw rate). IMU: a_x, a_y (specific force, body), w_z. No biases.

Planned pieces:
- predict: kinematics x' = vx cos psi - vy sin psi, y' = vx sin psi + vy cos psi,
  psi' = w, vx' = a_x + w vy, vy' = a_y - w vx; Jacobian F (6x6); P <- F P F^T + (process noise)
  OPEN: how the IMU enters (inputs vs updates), model for w', G and Q
  (docs/state_definition.md)
- update (per landmark observation): lift to 3D pose (roll = pitch = 0, z = z0),
  predicted pixel, Jacobian H (2x6; zero in the vx, vy, w columns), innovation,
  Mahalanobis gating (chi^2, 2 dof), Joseph-form covariance update; wrap psi after the update
- keep P symmetric; log innovations and NIS for consistency checks

TODO: implement; derivations go in docs/derivations/.
"""
