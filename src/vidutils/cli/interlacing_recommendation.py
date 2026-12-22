"""Recommend interlacing treatment from consecutive-frame cadence traces."""

import argparse

from vidutils.vhs import interlacing_recommendation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", nargs="+")
    parser.add_argument("--motion-floor", type=float, default=2)
    args = parser.parse_args()
    for path in args.trace:
        result = interlacing_recommendation.recommend_interlacing(interlacing_recommendation.read_trace(path), motion_floor=args.motion_floor)
        print(path)
        print(result)
        print("Evidence windows:", result.window_counts)
        if detail := result.inconclusive_detail():
            print(f"Inconclusive breakdown: {detail}.")


if __name__ == "__main__":
    raise SystemExit(main())
