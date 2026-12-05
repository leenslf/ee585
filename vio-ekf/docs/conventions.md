# Conventions

## Quaternions
- Hamilton convention, stored `[w, x, y, z]`, unit norm (Solà 2017).
- `q_WB` rotates body vectors into world: `v_W = R(q_WB) v_B`.
- Composition: `q_WC = q_WB ⊗ q_BC`.
- Local (right) perturbation: `q = q̂ ⊗ Exp(δθ)`, so δθ is in the body frame.
- scipy `Rotation` uses `[x, y, z, w]`: always convert explicitly in `quaternion.py`.

## Frames
| Frame | Definition |
|---|---|
| W (world) | right-handed, z up, gravity `[0, 0, -9.81]` |
| B (body) | IMU frame: x forward, y left, z up |
| C (camera) | optical: x right, y down, z forward |

**CARLA is left-handed** (x forward, y right, z up; rotations in degrees). Convert on
recording: flip y (`y → -y`); roll and yaw change sign, pitch keeps its sign. All files
on disk are in our frames. Tested in `tests/test_quaternion.py`.

## Transforms
`T_AB` maps points from frame B to frame A: `p_A = R_AB p_B + t_AB`.

## Units and time
SI units, radians internally (degrees only in configs, suffixed `_deg`).
Timestamps are int64 nanoseconds on disk, seconds (float64) inside the filter.
