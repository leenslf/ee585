# Metrics

| Metric | Definition | Use |
|---|---|---|
| NEES | `ε_k = e_kᵀ P_k⁻¹ e_k`, e = `[x̂−x, ŷ−y, wrap(ψ̂−ψ), v̂x−vx, v̂y−vy, ω̂−ω]` (6 dof) | consistency |
| ANEES | mean of NEES over M Monte Carlo runs; 95 % χ² bounds for M·6 dof, divided by M | consistency |
| NIS | `νᵀ S⁻¹ ν` per observation (2 dof) | measurement model check |
| ±3σ | error in x, y, ψ, vx, vy, ω vs `3√P_ii` | visual consistency |
| ATE | RMSE of xy position after alignment (evo `evo_ape`) | accuracy |
| RPE | relative error over fixed distances (evo `evo_rpe`) | drift |

Alignment for ATE/RPE: none for CARLA recordings (filter is initialised in the world
frame); SE(3) Umeyama for EuRoC/TUM-VI. The estimate is lifted to 3D for evo
(z = z₀, roll = pitch = 0); report only planar (xy) errors. State which one in every figure caption.
