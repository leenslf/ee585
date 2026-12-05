# State definition

Planar vehicle model. The filter estimates only these 4 states; everything else
(height, roll, pitch, IMU biases) is fixed or not modelled. Assumptions: see
`docs/notes/2026-12-05_planar_state.md`.

## State x (4)
| Index | Symbol | Meaning | Unit | Frame |
|---|---|---|---|---|
| 0 | x | position of B on the ground plane | m | W |
| 1 | y | position of B on the ground plane | m | W |
| 2 | ψ | heading (yaw), from the world x-axis, wrapped to (−π, π] | rad | W |
| 3 | v | forward speed along the heading (body x) | m/s | B |

Covariance P is 4×4 in this order. The heading error is always wrapped:
`e_ψ = wrap(ψ̂ − ψ)`.

## Inputs u (2), from the IMU
| Symbol | Meaning | IMU column |
|---|---|---|
| a | forward specific force, body x | `a_RS_S_x` |
| ω | yaw rate, body z | `w_RS_S_z` |

`a_m = a + n_a`, `ω_m = ω + n_ω`, white Gaussian. Discrete std: `σ = density / √dt`
(densities from `config/sensors/*.yaml`). No biases.

## Process model
Continuous: `ẋ = v cos ψ`, `ẏ = v sin ψ`, `ψ̇ = ω`, `v̇ = a`.

Discrete (Euler, IMU rate dt):
```
x⁺ = x + v cos ψ · dt
y⁺ = y + v sin ψ · dt
ψ⁺ = wrap(ψ + ω_m · dt)
v⁺ = v + a_m · dt
```
`P⁺ = F P Fᵀ + G Q Gᵀ`, `Q = diag(σ_a², σ_ω²)`, with
```
F = ∂f/∂x = [[1, 0, −v sin ψ·dt, cos ψ·dt],
             [0, 1,  v cos ψ·dt, sin ψ·dt],
             [0, 0,  1,          0       ],
             [0, 0,  0,          1       ]]
G = ∂f/∂u = [[0, 0], [0, 0], [0, dt], [dt, 0]]      # columns: a, ω
```

## Measurement
Lift the planar state to a 3D body pose with roll = pitch = 0 and a fixed height z₀:
`p_WB = [x, y, z₀]ᵀ`, `R_WB = R_z(ψ)`.

Landmark `ℓ_W` → `ℓ_B = R_z(ψ)ᵀ (ℓ_W − p_WB)` → `ℓ_C = R_CB ℓ_B + t_CB` → pinhole
pixel `(u, v_px)` (not the speed v), noise `σ_px`. H is 2×4 per observation.

## Ground truth for the 4 states
Derived from the 3D ground truth on disk (`docs/dataset_format.md`):
`x, y` = `p_RS_R_x, p_RS_R_y`; `ψ` = yaw of `q_WB` (`atan2(R₁₀, R₀₀)`);
`v` = `v_W · [cos ψ, sin ψ, 0]` (velocity along the heading).
