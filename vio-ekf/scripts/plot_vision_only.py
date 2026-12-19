"""Plot vision_only (PnP) estimates against ground truth."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vio import dataset
from vio.quaternion import wrap_angle


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seq", default="data/carla/town03_loop")
    p.add_argument("--run", default="results/carla_detected/smoke_test")
    args = p.parse_args()

    seq = dataset.load_sequence(args.seq)
    run_dir = Path(args.run)
    est = np.loadtxt(run_dir / "vision_only.csv", delimiter=",", skiprows=1)

    t_est, x_est, y_est, psi_est = est[:, 0], est[:, 1], est[:, 2], est[:, 3]
    x_gt = seq["t_WB"][:, 0]
    y_gt = seq["t_WB"][:, 1]
    R_gt = seq["R_WB"]
    psi_gt = np.arctan2(R_gt[:, 1, 0], R_gt[:, 0, 0])

    valid = ~np.isnan(x_est)
    pos_err = np.hypot(x_est[valid] - x_gt[valid], y_est[valid] - y_gt[valid])
    yaw_err = np.array([wrap_angle(a - b) for a, b in zip(psi_est[valid], psi_gt[valid])])
    yaw_err_deg = np.degrees(yaw_err)

    # Align estimated heading to GT branch cut for clean plotting
    psi_est_aligned = np.full_like(psi_est, np.nan)
    psi_est_aligned[valid] = psi_gt[valid] + yaw_err

    print(f"Valid frames : {valid.sum()} / {len(t_est)} ({100.0 * valid.mean():.1f}%)")
    if valid.any():
        print(f"Tracked span : t = {t_est[valid][0]:.2f}s -> {t_est[valid][-1]:.2f}s")
        print(f"XY RMSE      : {np.sqrt(np.mean(pos_err**2)):.3f} m  (median: {np.median(pos_err):.3f} m)")
        print(f"Heading RMSE : {np.sqrt(np.mean(yaw_err_deg**2)):.3f} deg")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # 1. Top-down 2D trajectory
    ax = axes[0, 0]
    ax.plot(x_gt, y_gt, "k-", lw=2, label="Ground Truth")
    ax.plot(x_est, y_est, "o-", ms=3, lw=1, label="Vision-Only (PnP)")
    ax.scatter(x_gt[0], y_gt[0], c="g", s=60, zorder=5, label="Start")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("2D Trajectory (World Frame)")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 2. x(t) and y(t)
    ax = axes[0, 1]
    ax.plot(t_est, x_gt, "k-", label="x GT")
    ax.plot(t_est, x_est, "r.", ms=4, label="x PnP")
    ax.plot(t_est, y_gt, "b--", label="y GT")
    ax.plot(t_est, y_est, "c.", ms=4, label="y PnP")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Position [m]")
    ax.set_title("Position vs Time")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 3. Heading psi(t)
    ax = axes[1, 0]
    ax.plot(t_est, np.degrees(psi_gt), "k-", label="psi GT")
    ax.plot(t_est, np.degrees(psi_est_aligned), "r.", ms=4, label="psi PnP")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Heading [deg]")
    ax.set_title("Heading vs Time")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 4. Horizontal position error
    ax = axes[1, 1]
    ax.plot(t_est[valid], pos_err, "m.-", ms=4)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("XY Error [m]")
    ax.set_title("Horizontal Position Error (Valid Frames)")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out_png = run_dir / "vision_only_vs_gt.png"
    plt.savefig(out_png, dpi=150)
    print(f"Saved plot -> {out_png}")
    plt.show()


if __name__ == "__main__":
    main()
    