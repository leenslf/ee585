"""Read/write datasets in the EuRoC ASL folder layout."""

from pathlib import Path
import numpy as np
import yaml

from .quaternion import quat_to_rot


def _read_csv_rows(path: Path) -> list[list[str]]:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rows.append([col.strip() for col in line.split(",")])
    return rows


def load_sequence(seq_dir: str | Path) -> dict:
    """Load an ASL-format sequence directory (data/carla/<seq> or .../mav0)."""
    root = Path(seq_dir)
    mav0 = root / "mav0" if (root / "mav0").exists() else root

    # 1. Camera calibration & frame list (cam0)
    cam_dir = mav0 / "cam0"
    cam_sensor = yaml.safe_load((cam_dir / "sensor.yaml").read_text())
    fu, fv, cu, cv = cam_sensor["intrinsics"]
    width, height = cam_sensor["resolution"]
    T_BS = np.asarray(cam_sensor["T_BS"]["data"], dtype=np.float64).reshape(4, 4)

    K = np.array([[fu, 0.0, cu], [0.0, fv, cv], [0.0, 0.0, 1.0]], dtype=np.float64)
    R_BC = T_BS[:3, :3]
    t_BC = T_BS[:3, 3]

    cam_rows = _read_csv_rows(cam_dir / "data.csv")
    t_cam_ns = np.array([int(r[0]) for r in cam_rows], dtype=np.int64)
    t_cam = t_cam_ns.astype(np.float64) * 1e-9
    images = [cam_dir / "data" / r[1] for r in cam_rows]

    # 2. Ground truth (state_groundtruth_estimate0) interpolated/matched to t_cam
    gt_rows = _read_csv_rows(mav0 / "state_groundtruth_estimate0" / "data.csv")
    gt_data = np.array([[float(x) for x in r] for r in gt_rows], dtype=np.float64)
    t_gt_ns = np.array([int(r[0]) for r in gt_rows], dtype=np.int64)
    t_gt = t_gt_ns.astype(np.float64) * 1e-9

    idx = np.searchsorted(t_gt_ns, t_cam_ns)
    idx = np.clip(idx, 0, len(t_gt_ns) - 1)
    # Pick closer neighbor if between two GT samples
    prev_idx = np.clip(idx - 1, 0, len(t_gt_ns) - 1)
    use_prev = np.abs(t_gt_ns[prev_idx] - t_cam_ns) < np.abs(t_gt_ns[idx] - t_cam_ns)
    idx = np.where(use_prev, prev_idx, idx)

    t_WB = gt_data[idx, 1:4]
    q_WB = gt_data[idx, 4:8]
    R_WB = quat_to_rot(q_WB)

    # 3. Landmarks (landmarks0/map.csv)
    lm_rows = _read_csv_rows(mav0 / "landmarks0" / "map.csv")
    landmark_map: dict[int, np.ndarray] = {}
    landmark_class: dict[int, str] = {}
    for r in lm_rows:
        lm_id = int(r[0])
        landmark_map[lm_id] = np.array([float(r[1]), float(r[2]), float(r[3])], dtype=np.float64)
        landmark_class[lm_id] = r[4]

    seq = {
        "mav0": mav0,
        "t_cam": t_cam,
        "images": images,
        "camera": {
            "K": K,
            "R_BC": R_BC,
            "t_BC": t_BC,
            "width": int(width),
            "height": int(height),
        },
        "width": int(width),
        "height": int(height),
        "R_WB": R_WB,
        "t_WB": t_WB,
        "t_gt": t_gt,
        "p_gt": gt_data[:, 1:4],
        "q_gt": gt_data[:, 4:8],
        "v_gt": gt_data[:, 8:11],
        "landmark_map": landmark_map,
        "landmark_class": landmark_class,
    }

    # 4. Optional IMU (imu0/data.csv) if generated/present
    imu_csv = mav0 / "imu0" / "data.csv"
    if imu_csv.exists():
        imu_rows = _read_csv_rows(imu_csv)
        if imu_rows:
            imu_arr = np.array([[float(x) for x in r] for r in imu_rows], dtype=np.float64)
            seq["t_imu"] = np.array([int(r[0]) for r in imu_rows], dtype=np.int64) * 1e-9
            seq["gyro"] = imu_arr[:, 1:4]
            seq["accel"] = imu_arr[:, 4:7]

    return seq