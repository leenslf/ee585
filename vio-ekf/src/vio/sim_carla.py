"""CARLA recording: world setup, landmark selection, synchronous recording.

This is the ONLY source of ground truth in the project: every trajectory, landmark
map and camera image comes from a CARLA recording made here.

Runs once per trajectory on the GPU machine (server: off-screen rendering).

Planned steps:
1. Connect to CARLA_HOST:CARLA_PORT, load the town from config/trajectories/*.yaml.
2. Enable synchronous mode with fixed_delta_seconds = sim_step_s.
3. Spawn ego vehicle (autopilot or scripted route) and attach sensors from
   config/sensors/*.yaml: RGB camera (+ optional depth, instance segmentation).
4. Select landmarks (poles, signs, traffic lights) via world.get_environment_objects /
   get_actors; store id, class and 3D position -> landmarks0/map.csv.
5. Each tick: record GT pose/velocity -> state_groundtruth_estimate0/data.csv,
   and every Nth tick save camera images -> cam0/data/<t_ns>.png.
6. Convert CARLA's left-handed frame to ours before writing (docs/conventions.md).
7. Write calibration (intrinsics from FOV/resolution, T_BS extrinsics) to sensor.yaml.

Notes: CARLA's own IMU is not used (no bias drift); IMU is generated offline in sensors.py.
TODO: implement.
"""
