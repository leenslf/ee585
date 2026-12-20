# State definition
(note by Leen: take this stuff with a grain of salt, i didn't lock in any of these assumptions because of any good reason, not yet at least. Feel free to change things)

Plain EKF. IMU drives the prediction, camera is the only update. Code: `vehicle_model.py`.
IMU biases are simulated but not estimated (absorbed by `noise_scale.imu`).

## State x (9)
| Index | Symbol | Unit | Frame |
|---|---|---|---|
| 0–2 | px, py, pz | m | W |
| 3–5 | vx, vy, vz | m/s | W |
| 6–8 | roll φ, pitch θ, yaw ψ | rad | `R_WB = R_z(ψ) R_y(θ) R_x(φ)` |

Angles and angle errors are wrapped to (−π, π].

## Input u (6)
One IMU sample, body frame: `u = [ω (3), f (3)]`, gyro [rad/s] and specific force [m/s²].

## Process model (Euler step, dt = 5 ms)
```
p ← p + v dt
v ← v + (R_WB f + g) dt          g = [0, 0, −9.81]
angles ← angles + E(φ, θ) ω dt   E: body rates -> Euler-angle rates
```

## Covariance
`P ← F P Fᵀ + G Q Gᵀ`
- F (9×9): `∂p/∂v = I dt`, `∂v/∂angles = [∂R/∂φ f, ∂R/∂θ f, ∂R/∂ψ f] dt`, `∂angles/∂(φ, θ)` from ∂E.
- G (9×6): `∂angles/∂n_g = E dt`, `∂v/∂n_a = R dt`.
- `Q = diag(σ_g² I₃, σ_a² I₃)`, `σ = noise_scale.imu · density / √dt`.

## Camera update
`ℓ_C = R_BCᵀ (R_WBᵀ (ℓ_W − p) − t_BC)`, `z = π(K, ℓ_C)`. H is 2×9 per landmark, zero in the velocity columns.

The previous planar 6-state model is in git history.
