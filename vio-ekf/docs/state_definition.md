# State definition

## Nominal state x (16)
| Index | Symbol | Meaning | Frame |
|---|---|---|---|
| 0–2 | p | position of B | W |
| 3–5 | v | velocity of B | W |
| 6–9 | q | orientation `q_WB` `[w,x,y,z]` | W←B |
| 10–12 | b_a | accelerometer bias | B |
| 13–15 | b_w | gyroscope bias | B |

Gravity is a known constant (not estimated).

## Error state δx (15)
| Index | Symbol |
|---|---|
| 0–2 | δp |
| 3–5 | δv |
| 6–8 | δθ (local, body frame) |
| 9–11 | δb_a |
| 12–14 | δb_w |

Covariance P is 15×15 in this order.

## IMU model
`a_m = R_WBᵀ (a_W − g) + b_a + n_a`, `ω_m = ω_B + b_w + n_w`,
`ḃ_a = n_ba`, `ḃ_w = n_bw` (white noise / random walk).

## Measurement
Landmark `ℓ_W` → `ℓ_C = R_CB (R_WBᵀ (ℓ_W − p) ) + t_CB` → pinhole `(u, v)`, noise `σ_px`.
