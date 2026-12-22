"""Compare fixed pairing and 3:2-like repeat evidence in probe CSVs."""

import argparse

from vidutils.vhs import summarize_cadence_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", nargs="+")
    parser.add_argument("--motion-floor", type=float, default=2)
    args = parser.parse_args()
    for path in args.trace:
        summarize_cadence_trace.summarize(path, args.motion_floor)


if __name__ == "__main__":
    raise SystemExit(main())
