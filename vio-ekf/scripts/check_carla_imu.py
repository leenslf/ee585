"""Sanity-check the recorded CARLA IMU (imu0/data.csv) against the ground truth.

Run once after recording. For every axis it compares the IMU with the same quantity
computed from the GT (state_groundtruth_estimate0):
    gyro   body angular rate from consecutive GT orientations: R_k^T R_{k+1} ~ I + [w] dt
    accel  specific force R_WB^T (dv_W/dt - g), g = [0, 0, -9.81]
and prints, per axis, the correlation and RMS difference. What to look for:
    corr close to +1     axis and sign are right
    corr close to -1     sign flipped -> fix vio/imu.carla_to_body
    at rest, accel z ~ +9.81 (CARLA includes gravity); ~0 would mean it does not
Spikes in the plot (accel especially) show how noisy CARLA's own signal is.

Usage:
    python scripts/check_carla_imu.py --sequence data/carla/town03_loop [--plot imu_check.png]
"""
import argparse

import numpy as np

from vio import dataset
from vio.quaternion import quat_to_rot

GRAVITY_W = np.array([0.0, 0.0, -9.81])


def gt_body_rate(t: np.ndarray, R: np.ndarray) -> np.ndarray:
    """(N, 3) body angular rate from GT orientations (forward difference, last row repeated)."""
    dR = np.einsum("nji,njk->nik", R[:-1], R[1:])            # R_k^T R_{k+1}
    skew = 0.5 * (dR - np.swapaxes(dR, 1, 2))
    w = np.stack([skew[:, 2, 1], skew[:, 0, 2], skew[:, 1, 0]], axis=1) / np.diff(t)[:, None]
    return np.vstack([w, w[-1:]])


def gt_specific_force(t: np.ndarray, v_W: np.ndarray, R: np.ndarray) -> np.ndarray:
    a_W = np.gradient(v_W, t, axis=0)
    return np.einsum("nji,nj->ni", R, a_W - GRAVITY_W)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sequence", required=True)
    p.add_argument("--plot", default=None, help="save a per-axis plot to this file")
    args = p.parse_args()

    seq = dataset.load_sequence(args.sequence)
    if "t_imu" not in seq:
        raise SystemExit("no imu0/data.csv in this sequence: record it again with the IMU")

    t_imu, gyro, accel = seq["t_imu"], seq["gyro"], seq["accel"]
    t_gt = seq["t_gt"]
    if len(t_imu) != len(t_gt) or not np.allclose(t_imu, t_gt):
        raise SystemExit(f"IMU and GT timestamps differ ({len(t_imu)} vs {len(t_gt)} samples)")

    R = quat_to_rot(seq["q_gt"])
    w_gt = gt_body_rate(t_gt, R)
    f_gt = gt_specific_force(t_gt, seq["v_gt"], R)

    print(f"{len(t_imu)} samples, {t_imu[-1] - t_imu[0]:.1f} s, "
          f"rate {1.0 / np.median(np.diff(t_imu)):.1f} Hz\n")
    print(f"{'signal':8s} {'corr':>7s} {'rms diff':>10s} {'rms signal':>11s}")
    for name, meas, ref in (("gyro", gyro, w_gt), ("accel", accel, f_gt)):
        for i, axis in enumerate("xyz"):
            constant = min(meas[:, i].std(), ref[:, i].std()) < 1e-9
            corr = np.nan if constant else np.corrcoef(meas[:, i], ref[:, i])[0, 1]
            rms = np.sqrt(np.mean((meas[:, i] - ref[:, i]) ** 2))
            print(f"{name + '_' + axis:8s} {corr:7.3f} {rms:10.4f} {np.sqrt(np.mean(ref[:, i]**2)):11.4f}")

    speed = np.linalg.norm(seq["v_gt"], axis=1)
    rest = speed < 0.05
    if rest.any():
        print(f"\nat rest ({rest.sum()} samples): accel mean {accel[rest].mean(axis=0).round(3)}, "
              f"gyro mean {gyro[rest].mean(axis=0).round(5)}")
        print("expected: accel ~ [0, 0, +9.81] on level ground, gyro ~ 0")
    else:
        print("\nthe car never stands still: no at-rest check")

    if args.plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 2, sharex=True, figsize=(12, 8))
        for col, (name, meas, ref, unit) in enumerate((
            ("gyro", gyro, w_gt, "rad/s"), ("accel", accel, f_gt, "m/s^2"),
        )):
            for i, axis in enumerate("xyz"):
                ax = axes[i, col]
                ax.plot(t_imu, meas[:, i], lw=0.6, label="CARLA IMU")
                ax.plot(t_gt, ref[:, i], lw=0.6, label="from GT")
                ax.set_ylabel(f"{name} {axis} [{unit}]")
        axes[0, 0].legend()
        for ax in axes[-1]:
            ax.set_xlabel("t [s]")
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"plot -> {args.plot}")


if __name__ == "__main__":
    main()
