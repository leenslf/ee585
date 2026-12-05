"""Run one estimator (ekf | imu_only | vision_only) on one sequence.

Output: results/<experiment>/<run-id>/ including a copy of the resolved config.

Usage:
    python scripts/run_filter.py --config config/experiments/carla_detected.yaml
"""
import argparse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--run-id", default=None, help="default: timestamp")
    p.parse_args()
    raise NotImplementedError("TODO: call vio.run")


if __name__ == "__main__":
    main()
