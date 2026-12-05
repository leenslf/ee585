"""Read/write datasets in the EuRoC ASL folder layout.

Supports: our own CARLA recordings, EuRoC MAV, TUM-VI.
Layout and column names are specified in docs/dataset_format.md.

Planned:
- loaders for imu0, cam0, state_groundtruth_estimate0, landmarks0 (ours only)
- sensor.yaml parsing (T_BS, intrinsics, noise densities)
- writers used by sim_carla.py / generate_dataset.py
- timestamps stored as int64 nanoseconds; never as floats on disk

TODO: implement.
"""
