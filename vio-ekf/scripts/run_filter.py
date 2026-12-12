"""Run the estimators of one experiment on one sequence.

Output: results/<experiment>/<run-id>/ including a copy of the resolved config.

Usage:
    python scripts/run_filter.py --config config/experiments/carla_detected.yaml
"""
import argparse
from datetime import datetime

from vio.run import run_experiment


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--run-id", default=None, help="default: timestamp")
    args = p.parse_args()
    run_id = args.run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_experiment(args.config, run_id)


if __name__ == "__main__":
    main()
