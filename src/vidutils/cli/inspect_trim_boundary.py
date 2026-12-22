"""Compare a trim's source, kept tail, and ending inspection clip by frame hash."""

from __future__ import annotations

import argparse
from pathlib import Path

from vidutils.trimming import inspect_trim_boundary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("video", type=Path, help="Original source video")
    parser.add_argument(
        "--cut-time",
        type=float,
        help="Cut time in source-stream seconds (defaults to a fresh detection)",
    )
    parser.add_argument(
        "--kept-output",
        type=Path,
        help="Trimmed output (default: {input}_trimmed.mkv)",
    )
    parser.add_argument(
        "--end-clip",
        type=Path,
        help="Ending inspection clip (default: {input}_end.mkv)",
    )
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=2.0,
        help="Source time sampled on either side of the cut (default 2 seconds)",
    )
    args = parser.parse_args(argv)
    if args.window_seconds <= 0.0:
        parser.error("--window-seconds must be positive")
    if not args.video.is_file():
        parser.error(f"File not found: {args.video}")

    kept_output = args.kept_output or args.video.with_name(
        f"{args.video.stem}_trimmed.mkv"
    )
    end_clip = args.end_clip or args.video.with_name(f"{args.video.stem}_end.mkv")
    for path in (kept_output, end_clip):
        if not path.is_file():
            parser.error(f"File not found: {path}")

    try:
        cut_time_s = inspect_trim_boundary._resolve_cut_time(args.video, args.cut_time)
        comparison = inspect_trim_boundary.compare_boundary_frames(
            args.video,
            kept_output,
            end_clip,
            cut_time_s,
            args.window_seconds,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(inspect_trim_boundary.format_comparison(comparison))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
