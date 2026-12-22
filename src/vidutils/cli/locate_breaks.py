"""Find repeated reference-image matches in a video and report their timestamps."""

from __future__ import annotations

import argparse
import cProfile
import glob
import math
from contextlib import nullcontext
from pathlib import Path

from vidutils.breaks import locate_breaks
from vidutils.core.time_utils import format_hms


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").split("\n\n")[0]
    )
    parser.add_argument("video", type=Path, help="Input video file")
    parser.add_argument(
        "--reference",
        type=Path,
        action="append",
        required=True,
        help=(
            "Reference image path or wildcard pattern. Repeat for additional "
            'paths or patterns. Use double quotes around patterns in CMD '
            '(e.g. --reference "refs\\logo*.png").'
        ),
    )
    parser.add_argument(
        "--skip-ahead",
        type=locate_breaks.parse_duration,
        required=True,
        metavar="DURATION",
        help="Resume searching at least this long after each selected match (seconds, MM:SS, or HH:MM:SS)",
    )
    parser.add_argument(
        "--match-window",
        type=locate_breaks.parse_duration,
        default=locate_breaks.DEFAULT_MATCH_WINDOW_SECONDS,
        metavar="DURATION",
        help=(
            "Keep the last match within this duration after the first hit "
            "(seconds, MM:SS, or HH:MM:SS; default 30 seconds; 0 keeps the first hit)"
        ),
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=locate_breaks.DEFAULT_MSE_THRESHOLD,
        help=f"Maximum grayscale MSE for a match (default {locate_breaks.DEFAULT_MSE_THRESHOLD})",
    )
    parser.add_argument(
        "--sample-interval",
        type=float,
        default=locate_breaks.DEFAULT_SAMPLE_INTERVAL_SECONDS,
        metavar="SECONDS",
        help=f"Seconds between sampled frames (default {locate_breaks.DEFAULT_SAMPLE_INTERVAL_SECONDS})",
    )
    parser.add_argument(
        "--max-pixel-shift",
        type=int,
        default=locate_breaks.DEFAULT_MAX_PIXEL_SHIFT,
        metavar="PIXELS",
        help=(
            "Compare each reference shifted by every vertical/horizontal "
            "offset from -PIXELS through +PIXELS "
            f"(default {locate_breaks.DEFAULT_MAX_PIXEL_SHIFT})"
        ),
    )
    parser.add_argument(
        "--no-bounded-normalize-luminance",
        action="store_true",
        help="Disable bounded luminance normalization in the comparison box",
    )
    parser.add_argument(
        "--use-bgr",
        action="store_true",
        help=(
            "Derive grayscale from BGR using a shared converter. "
            "By default, use the Y plane directly when supported."
        ),
    )
    parser.add_argument(
        "--start-at",
        type=locate_breaks.parse_duration,
        default=0.0,
        metavar="DURATION",
        help=(
            "Start searching at this stream timestamp "
            "(seconds, MM:SS, or HH:MM:SS; default 0)"
        ),
    )
    parser.add_argument(
        "--stop-at",
        type=locate_breaks.parse_duration,
        metavar="DURATION",
        help=(
            "Stop searching at this stream timestamp (exclusive; seconds, "
            "MM:SS, or HH:MM:SS)"
        ),
    )
    parser.add_argument(
        "--max-matches",
        type=int,
        help="Stop after this many matches",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the existing {video-stem}.cuts.txt file",
    )
    parser.add_argument(
        "--cuts-file",
        type=Path,
        help="Cut-points output path (default: {video-stem}.cuts.txt beside the video)",
    )
    parser.add_argument("--reference-order", choices=("exact", "adaptive"), default="exact",
                        help="Exact scores every reference. Adaptive checks frequent and current-video winners first.")
    parser.add_argument("--hot-accept-threshold", type=float,
                        help="Adaptive MSE cutoff for skipping the cold tier (default: --threshold).")
    parser.add_argument("--reference-stats", type=Path,
                        help="JSON usage file (adaptive default: .locate-breaks-stats.json beside the video).")
    parser.add_argument("--profile", action="store_true",
                        help="Print the 20 most expensive functions by cumulative time.")
    args = parser.parse_args(argv)

    if not args.video.is_file():
        parser.error(f"File not found: {args.video}")
    cuts_file = args.cuts_file or locate_breaks.default_cuts_file_path(args.video)
    if cuts_file.exists() and not args.overwrite:
        parser.error(
            f"Cut-points file already exists: {cuts_file}; use --overwrite to replace it"
        )
    references = []
    for reference in args.reference:
        if reference.is_file():
            references.append(reference)
        elif glob.has_magic(str(reference)):
            matches = sorted(
                path for name in glob.iglob(str(reference))
                if (path := Path(name)).is_file()
            )
            if not matches:
                parser.error(f"Reference pattern matched no files: {reference}")
            references.extend(matches)
        else:
            parser.error(f"Reference image not found: {reference}")
    if not math.isfinite(args.skip_ahead) or args.skip_ahead <= 0:
        parser.error("--skip-ahead must be greater than zero")
    if not math.isfinite(args.threshold) or args.threshold < 0:
        parser.error("--threshold must be non-negative")
    if args.hot_accept_threshold is not None and (
        args.reference_order != "adaptive"
        or not 0 <= args.hot_accept_threshold <= args.threshold
    ):
        parser.error("--hot-accept-threshold requires adaptive order and a value between zero and --threshold")
    if not math.isfinite(args.sample_interval) or args.sample_interval <= 0:
        parser.error("--sample-interval must be greater than zero")
    if args.max_pixel_shift < 0:
        parser.error("--max-pixel-shift must be non-negative")
    if not math.isfinite(args.start_at) or args.start_at < 0:
        parser.error("--start-at must be finite and non-negative")
    if args.stop_at is not None and args.stop_at <= args.start_at:
        parser.error("--stop-at must be greater than --start-at")
    if args.max_matches is not None and args.max_matches <= 0:
        parser.error("--max-matches must be greater than zero")

    profile = cProfile.Profile() if args.profile else None
    with cuts_file.open("w", encoding="utf-8") as cuts_output, (
        profile if profile is not None else nullcontext()
    ):
        matches = locate_breaks.find_reference_matches(
            args.video,
            references,
            reference_order=args.reference_order,
            hot_accept_threshold=args.hot_accept_threshold,
            reference_stats=args.reference_stats if args.reference_stats is not None else (
                args.video.with_name(".locate-breaks-stats.json")
                if args.reference_order == "adaptive" else None
            ),
            skip_ahead_s=args.skip_ahead,
            match_window_s=args.match_window,
            mse_threshold=args.threshold,
            sample_interval_s=args.sample_interval,
            max_pixel_shift=args.max_pixel_shift,
            bounded_normalize_luminance=(
                not args.no_bounded_normalize_luminance
            ),
            use_bgr=args.use_bgr,
            start_at_s=args.start_at,
            stop_at_s=args.stop_at,
            max_matches=args.max_matches,
            on_match=lambda match: locate_breaks.write_cut_point(cuts_output, match),
        )
    if profile is not None:
        import pstats

        pstats.Stats(profile).strip_dirs().sort_stats("cumulative").print_stats(20)
    print(f"Cut points written to: {cuts_file}")
    if not matches:
        print("No matching frames found.")
        return 0

    for index, match in enumerate(matches, start=1):
        print(
            f"{index}. {format_hms(match.timestamp_s)} "
            f"(length {locate_breaks.format_clock(locate_breaks.match_interval_seconds(matches[:index - 1], match.timestamp_s))}) "
            f"({match.timestamp_s:.3f}s)  "
            f"MSE={match.distance:.2f}  reference={match.reference}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
