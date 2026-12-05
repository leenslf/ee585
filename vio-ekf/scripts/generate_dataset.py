"""Generate IMU and landmark measurements from a recorded CARLA GT sequence.

Writes imu0/ and landmarks0/data.csv into the sequence folder. The landmark
measurement source (`detected`: front end on the CARLA images, or `synthetic`:
projection of the CARLA landmarks + pixel noise) and the RNG seed come from the
experiment config.

Usage:
    python scripts/generate_dataset.py --config config/experiments/mc_synthetic.yaml --seed 0
"""
import argparse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.parse_args()
    raise NotImplementedError("TODO: call vio.sensors / vio.frontend / vio.dataset")


if __name__ == "__main__":
    main()
