"""Collect MSE samples around expected reference-image occurrences."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from vidutils.breaks import investigate_mse
from vidutils.core.time_utils import parse_duration


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("--reference", type=Path, action="append", required=True)
    parser.add_argument("--expected", type=parse_duration, action="append", required=True)
    parser.add_argument("--window", type=float, default=30.0, metavar="SECONDS")
    parser.add_argument("--sample-interval", type=float, default=0.1, metavar="SECONDS")
    parser.add_argument("--max-pixel-shift", type=int, default=0, metavar="PIXELS")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("mse-investigation.csv"),
        help="Accumulated CSV path (default: mse-investigation.csv)",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--report-best",
        action="store_true",
        help="Print the lowest-MSE sampled frame for each reference",
    )
    args = parser.parse_args(argv)

    if not args.video.is_file():
        parser.error(f"Video not found: {args.video}")
    for reference in args.reference:
        if not reference.is_file():
            parser.error(f"Reference image not found: {reference}")
    if len(args.reference) != len(args.expected):
        parser.error("--reference and --expected must be supplied the same number of times")
    if args.window < 0 or not math.isfinite(args.window):
        parser.error("--window must be finite and non-negative")
    if args.sample_interval <= 0 or not math.isfinite(args.sample_interval):
        parser.error("--sample-interval must be finite and positive")
    if args.max_pixel_shift < 0:
        parser.error("--max-pixel-shift must be non-negative")

    try:
        rows = investigate_mse.collect_samples(
            args.video,
            args.reference,
            args.expected,
            window_s=args.window,
            sample_interval_s=args.sample_interval,
            max_pixel_shift=args.max_pixel_shift,
        )
        investigate_mse.append_csv(args.output, rows, args.overwrite)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.report_best:
        investigate_mse.print_best_matches(rows)
    print(f"Wrote {len(rows)} samples to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
