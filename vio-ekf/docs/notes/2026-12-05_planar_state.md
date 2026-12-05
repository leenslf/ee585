# 2026-12-05: planar 4-state model

Decision: the filter estimates only `x, y, ψ, v` (docs/state_definition.md). This
replaces the 16-state error-state EKF (p, v, q, b_a, b_w).

Consequences:
- Plain EKF instead of an error-state EKF: no quaternion in the state, so there is no
  injection/reset step. The only manifold detail is wrapping ψ.
- IMU is a control input, not a state: only forward specific force (body x) and
  yaw rate (body z) are used.
- IMU biases are not estimated and **not simulated** (generated IMU = truth + white
  noise), so the filter model matches the data in the Monte Carlo study.
- Camera measurement is unchanged (pixels of known 3D landmarks); the 4-state pose
  is lifted to 3D with roll = pitch = 0 and height z₀ = initial ground-truth z.
- Data on disk stays full 3D (EuRoC layout); the 4-state truth is derived from it.

Assumptions and the error they cause on CARLA data (check on recordings):
- Flat ground: slopes add `g sin θ` to the measured forward specific force and change
  the true camera height/pitch. Town03 has slopes.
- No lateral slip: velocity is along the heading.
- Euler discretisation at 200 Hz.
If these errors show up as NEES > χ² bounds, add process noise rather than states.
