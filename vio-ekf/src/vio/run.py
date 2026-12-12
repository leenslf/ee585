"""Run the estimators of one experiment and save their outputs.

Each estimator's loop lives in its own module; this file only loads the data, calls
them and writes results/<experiment>/<run-id>/:
    config.yaml        copy of the experiment config
    <estimator>.csv    one row per output time (NaN rows = no estimate)

Ground truth is NOT passed to the estimators, except the initial pose.
"""

from pathlib import Path

import cv2
import numpy as np
import yaml

from . import dataset
from .vision_only import planarize_pose, run_vision_only_detected


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text())


def run_vision_only(seq: dict, exp: dict, out_dir: Path) -> None:
    cfg = load_yaml(exp["vision_only"])
    # initial pose from GT at the first camera time
    pose0 = np.array(planarize_pose(seq["R_WB"][0], seq["t_WB"][0]))
    z0 = float(seq["t_WB"][0][2])
    images = (cv2.imread(str(p))[..., ::-1] for p in seq["images"])  # one at a time, BGR -> RGB

    t, poses = run_vision_only_detected(
        seq["t_cam"], images, seq["landmark_map"], seq["landmark_class"],
        seq["camera"], cfg, pose0, z0,
    )
    np.savetxt(out_dir / "vision_only.csv", np.column_stack([t, poses]),
               delimiter=",", header="t,x,y,psi", comments="")


ESTIMATORS = {"vision_only": run_vision_only}  # TODO: ekf, imu_only


def run_experiment(exp_path, run_id: str) -> None:
    exp = load_yaml(exp_path)
    seq = dataset.load_sequence(exp["sequence"])  # dict: docs/dataset_format.md
    seq["camera"]["max_range_m"] = load_yaml(exp["sensors"])["camera"]["max_range_m"]

    out_dir = Path("results") / exp["name"] / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(exp, sort_keys=False))

    for name in exp["estimators"]:
        if name not in ESTIMATORS:
            print(f"skipping {name}: not implemented yet")
            continue
        ESTIMATORS[name](seq, exp, out_dir)
    print(f"results -> {out_dir}")
