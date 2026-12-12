"""Measure the detector's pixel error: detected pixel - pixel projected from the GT pose.
Gives sigma_px for the EKF's R (std) and any bias in REFERENCE_POINT_IN_BOX (mean).
Use a sequence the filter is NOT evaluated on.

Usage:
    python scripts/measure_detector_noise.py --sequence data/carla/<calib_sequence>
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from vio.camera import associate, detect_landmarks, visible_landmarks, world_to_camera


# ---------------------------------------------------------------- 1. load

def load_sequence(path: str) -> dict:
    """NOTE for whoever implements the data loaders (vio/dataset.py): fill this in with
    them. The rest of the script only relies on the dict below.

    Returns:
        {
          "t_cam":  (N,) camera times [s],
          "images": (N,) image file paths (cam0/data/<t_ns>.png), in the order of t_cam,
          "R_WB":   (N, 3, 3) GT body orientation at each camera time (v_W = R_WB v_B),
          "t_WB":   (N, 3) GT body position at each camera time [m],
          "landmark_map":   {id: (3,) position in W [m]}      (landmarks0/map.csv),
          "landmark_class": {id: class name}                  (landmarks0/map.csv),
          "camera": {"K": (3, 3), "R_BC": (3, 3), "t_BC": (3,),
                     "width": int, "height": int, "max_range_m": float},
        }

    Data assumptions:
    - Everything is already in OUR world frame (right-handed, z up), converted from
      CARLA when recorded (docs/conventions.md): map positions and GT poses alike.
    - GT is the full 3D pose (not planar). R_WB = quaternion.quat_to_rot(q_RS_w..z),
      columns are [w, x, y, z]. GT at the camera times: take the GT row with the same
      timestamp (CARLA ticks are synchronous), else interpolate.
    - R_BC includes the optical-axis permutation: camera axes are x right, y down,
      z forward (camera.world_to_camera). The config's rpy_deg [0, 0, 0] alone is NOT R_BC.
    - Classes are the map class names used in camera.COCO_TO_MAP_CLASS
      (e.g. "TrafficLight", "TrafficSigns").
    - Images are read here with OpenCV (BGR) and flipped to RGB.
    """
    raise NotImplementedError("TODO: build from the vio.dataset loaders (see docstring)")


# ---------------------------------------------------------------- 2. residuals

def frame_residuals(
    image: np.ndarray,
    R_WB: np.ndarray,
    t_WB: np.ndarray,
    landmark_map: dict[int, np.ndarray],
    landmark_class: dict[int, str],
    camera: dict,
    gate_px: float,
) -> list[tuple]:
    """One frame -> one row (id, class, depth [m], du [px], dv [px]) per matched detection."""
    c = camera
    uv_det, cls_det = detect_landmarks(image)
    ids_pred, uv_pred = visible_landmarks(
        R_WB, t_WB, landmark_map, c["K"], c["R_BC"], c["t_BC"],
        c["width"], c["height"], c["max_range_m"],
    )
    cls_pred = np.array([landmark_class[i] for i in ids_pred], dtype=str)
    ids = associate(uv_det, cls_det, ids_pred, uv_pred, cls_pred, gate_px)

    rows = []
    for d in np.flatnonzero(ids >= 0):
        lm_id = ids[d]
        k = np.flatnonzero(ids_pred == lm_id)[0]
        du, dv = uv_det[d] - uv_pred[k]
        depth = world_to_camera(landmark_map[lm_id][None], R_WB, t_WB, c["R_BC"], c["t_BC"])[0, 2]
        rows.append((int(lm_id), landmark_class[lm_id], float(depth), float(du), float(dv)))
    return rows


# ---------------------------------------------------------------- 3. summary

def robust_std(x: pd.Series) -> float:
    """1.4826 * median absolute deviation: equals the std for Gaussian data, but a few
    mismatches do not inflate it."""
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def summarize(df: pd.DataFrame) -> None:
    """Per class and overall: n, mean du/dv (bias), robust std du/dv (sigma_px)."""
    groups = list(df.groupby("class")) + [("all", df)]
    print(f"{'class':<14}{'n':>6}{'mean_du':>9}{'mean_dv':>9}{'std_du':>8}{'std_dv':>8}")
    for name, g in groups:
        print(f"{name:<14}{len(g):>6}{g.du.mean():>9.2f}{g.dv.mean():>9.2f}"
              f"{robust_std(g.du):>8.2f}{robust_std(g.dv):>8.2f}")


# ---------------------------------------------------------------- main

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sequence", required=True, help="calibration sequence (not a test one)")
    p.add_argument("--gate-px", type=float, default=30.0)
    p.add_argument("--every", type=int, default=1, help="use every n-th frame (YOLO is slow)")
    args = p.parse_args()

    seq = load_sequence(args.sequence)
    rows = []
    for k in range(0, len(seq["t_cam"]), args.every):
        image = cv2.imread(str(seq["images"][k]))[..., ::-1]  # BGR -> RGB
        for row in frame_residuals(
            image, seq["R_WB"][k], seq["t_WB"][k],
            seq["landmark_map"], seq["landmark_class"], seq["camera"], args.gate_px,
        ):
            rows.append((seq["t_cam"][k], *row))

    df = pd.DataFrame(rows, columns=["t", "id", "class", "depth", "du", "dv"])
    out = Path("results/detector_noise") / Path(args.sequence).name
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "residuals.csv", index=False)
    print(f"{len(df)} matched detections -> {out / 'residuals.csv'}")
    if len(df):
        summarize(df)


if __name__ == "__main__":
    main()
# The main result is the pixel error per class, summarized by its bias and spread. 
# std_du, std_dv → σ_px. Take the all row (or the larger of the two)
# mean_du, mean_dv → bias.