# Metrics

| Metric | Definition | Use |
|---|---|---|
| NEES | `ε_k = e_kᵀ P_k⁻¹ e_k`, e = 15-dim error (rotation via Log) | consistency |
| ANEES | mean of NEES over M Monte Carlo runs; 95 % χ² bounds for M·15 dof, divided by M | consistency |
| NIS | `νᵀ S⁻¹ ν` per observation (2 dof) | measurement model check |
| ±3σ | error per component vs `3√P_ii` | visual consistency |
| ATE | RMSE of position after alignment (evo `evo_ape`) | accuracy |
| RPE | relative error over fixed distances (evo `evo_rpe`) | drift |

Alignment for ATE/RPE: none for CARLA recordings (filter is initialised in the world
frame); SE(3) Umeyama for EuRoC/TUM-VI. State which one in every figure caption.
