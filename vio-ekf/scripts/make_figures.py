"""Make report figures from results/<experiment>/.

Usage:
    python scripts/make_figures.py --experiment results/mc_synthetic --out reports/interim/figures
"""
import argparse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiment", required=True)
    p.add_argument("--out", required=True)
    p.parse_args()
    raise NotImplementedError("TODO: call vio.plots")


if __name__ == "__main__":
    main()
