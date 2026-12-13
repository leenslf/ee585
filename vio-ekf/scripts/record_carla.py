"""Record one CARLA trajectory (GT + RGB + landmark map) in ASL layout."""
import argparse
from vio.sim_carla import record_sequence


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trajectory", required=True)
    p.add_argument("--sensors", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--duration", type=float, default=None, help="Override duration_s for quick tests")
    args = p.parse_args()
    record_sequence(args.trajectory, args.sensors, args.out, duration_override_s=args.duration)


if __name__ == "__main__":
    main()