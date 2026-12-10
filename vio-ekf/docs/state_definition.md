# State definition
(note by Leen: take this stuff with a grain of salt, i didn't lock in any of these assumptions because of any good reason, not yet at least. Feel free to change things)


Planar vehicle model. The filter estimates only these 6 states; everything else
(height, roll, pitch, IMU biases) is fixed or not modelled.

Assumptions: flat ground (roll = pitch = 0, height z₀ = initial GT z); no IMU biases,
neither simulated nor estimated; plain EKF, ψ is the only angle to wrap. Lateral slip
is not assumed zero: it is estimated as `vy`. (Replaces the earlier 4-state model
`x, y, ψ, v`, which assumed no slip and used the gyro as an input.)

## State x (6)
| Index | Symbol | Meaning | Unit | Frame |
|---|---|---|---|---|
| 0 | x | position of B on the ground plane | m | W |
| 1 | y | position of B on the ground plane | m | W |
| 2 | ψ | heading (yaw), from the world x-axis, wrapped to (−π, π] | rad | W |
| 3 | vx | forward speed (body x) | m/s | B |
| 4 | vy | lateral speed (body y, left positive); ≈ 0 without slip | m/s | B |
| 5 | ω | yaw rate (body z) | rad/s | B |

Covariance P is 6×6 in this order. The heading error is always wrapped:
`e_ψ = wrap(ψ̂ − ψ)`.

## IMU
Columns used: `a_RS_S_x`, `a_RS_S_y` (specific force, body x/y) and `w_RS_S_z` (yaw rate).
`a_m = a + n_a`, `ω_m = ω + n_ω`, white Gaussian, no biases. Discrete std:
`σ = density / √dt` (densities from `config/sensors/*.yaml`).

OPEN (partner): with ω in the state the gyro cannot be a plain input. Options:
- A. `a_x, a_y` as inputs; ω a random walk; `w_z` as a 200 Hz update, `H = [0 0 0 0 0 1]`.
- B. no inputs (constant-velocity / turn-rate model); `a_x, a_y, w_z` all as updates.

The choice fixes the ω model, F, G, Q, the IMU update and what `imu_only.py` integrates.

## Process model
Kinematics (flat ground, body-frame velocity), valid whichever way the IMU enters:
```
ẋ  = vx cos ψ − vy sin ψ
ẏ  = vx sin ψ + vy cos ψ
ψ̇  = ω
v̇x = a_x + ω vy          (a_x, a_y: specific force, body frame; gravity has no
v̇y = a_y − ω vx           x/y component on flat ground)
```
The `± ω v` terms come from expressing the velocity in a rotating frame
(`v̇_B = a_B − ω × v_B`).

OPEN: the model for `ω̇`, the discretisation, F (6×6), G, Q (see IMU above).

## Measurement (camera)
Lift the planar state to a 3D body pose with roll = pitch = 0 and a fixed height z₀:
`p_WB = [x, y, z₀]ᵀ`, `R_WB = R_z(ψ)`.

Landmark `ℓ_W` → `ℓ_B = R_z(ψ)ᵀ (ℓ_W − p_WB)` → `ℓ_C = R_CB ℓ_B + t_CB` → pinhole
pixel `(u, v_px)`, noise `σ_px`. H is 2×6 per observation; only the columns of
x, y, ψ are non-zero (a single image does not see velocity or yaw rate).

## Ground truth for the 6 states
Derived from the 3D ground truth on disk (`docs/dataset_format.md`):
`x, y` = `p_RS_R_x, p_RS_R_y`; `ψ` = yaw of `q_WB` (`atan2(R₁₀, R₀₀)`);
`[vx, vy]` = first two entries of `R_z(ψ)ᵀ v_W` (world velocity rotated into the heading);
`ω` = body z angular rate from the GT orientation (`sensors.angular_rate_from_gt`),
equal to `ψ̇` on flat ground.
