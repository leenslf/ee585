"""Error-state EKF (Solà 2017). State layout: docs/state_definition.md.

Nominal state (16): p(3), v(3), q(4), b_a(3), b_w(3). Gravity is a known constant.
Error state (15):   dp, dv, dtheta, db_a, db_w.

Planned pieces:
- predict: nominal integration; error-state Jacobians F_x, F_i (G); Q_i from IMU noise
  densities and dt; P <- F P F^T + G Q G^T
- update (per landmark observation): predicted pixel, Jacobian H = H_x X_dx,
  innovation, Mahalanobis gating (chi^2, 2 dof), Joseph-form covariance update
- injection: x <- x (+) dx; reset: P <- G_reset P G_reset^T
- keep P symmetric; log innovations and NIS for consistency checks

TODO: implement; derivations go in docs/derivations/.
"""
