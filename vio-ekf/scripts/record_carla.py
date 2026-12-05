"""Record one CARLA trajectory (GT + RGB [+ depth/seg] + landmark map) in ASL layout.

Usage (GPU machine, carla-server running):
    python scripts/record_carla.py --trajectory config/trajectories/town03_loop.yaml \
        --sensors config/sensors/carla_rig.yaml --out data/carla/town03_loop
"""
import argparse


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trajectory", required=True)
    p.add_argument("--sensors", required=True)
    p.add_argument("--out", required=True)
    p.parse_args()
    raise NotImplementedError("TODO: call vio.sim_carla")


if __name__ == "__main__":
    main()
