"""Monte Carlo / multi-sequence benchmark: generate + run N seeds, then compute metrics.

Usage:
    python scripts/run_benchmark.py --config config/experiments/mc_synthetic.yaml
"""
import argparse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.parse_args()
    raise NotImplementedError("TODO: loop over seeds; call vio.run and vio.metrics")


if __name__ == "__main__":
    main()
