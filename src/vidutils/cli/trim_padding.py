"""Detect and trim uninformative padding at the beginning and end of a video."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from vidutils.trimming import trim_padding


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("video", type=Path, help="Input video file")
    parser.add_argument(
        "-o", "--output", type=Path,
        help="Output file (default: {input}_trimmed.mkv next to the input)",
    )
    parser.add_argument(
        "--threshold", type=float, default=trim_padding.DEFAULT_BLUE_THRESHOLD,
        help="Fraction of non-blue pixels above which a frame counts as content "
        f"(default {trim_padding.DEFAULT_BLUE_THRESHOLD})",
    )
    parser.add_argument(
        "--noise-entropy-threshold",
        type=float,
        default=trim_padding.DEFAULT_NOISE_ENTROPY_THRESHOLD,
        help="Local-entropy cutoff for classifying a frame as static noise "
        f"(default {trim_padding.DEFAULT_NOISE_ENTROPY_THRESHOLD}; lower values are more sensitive)",
    )
    parser.add_argument(
        "--black-entropy-threshold",
        type=float,
        default=trim_padding.DEFAULT_BLACK_ENTROPY_THRESHOLD,
        help="Local-entropy cutoff for a BLACK candidate, also requiring low brightness "
        f"(default {trim_padding.DEFAULT_BLACK_ENTROPY_THRESHOLD})",
    )
    parser.add_argument(
        "--black-brightness-threshold",
        type=float,
        default=trim_padding.DEFAULT_BLACK_BRIGHTNESS_THRESHOLD,
        help="Maximum mean 8-bit BGR intensity for BLACK classification "
        f"(default {trim_padding.DEFAULT_BLACK_BRIGHTNESS_THRESHOLD})",
    )
    parser.add_argument(
        "--dark-noise-entropy-threshold",
        type=float,
        default=trim_padding.DEFAULT_DARK_NOISE_ENTROPY_THRESHOLD,
        help=(
            "Upper local-entropy cutoff for DARK_NOISE classification; "
            "the lower bound is --black-entropy-threshold "
            f"(default {trim_padding.DEFAULT_DARK_NOISE_ENTROPY_THRESHOLD})"
        ),
    )
    parser.add_argument(
        "--dark-noise-min-entropy-threshold",
        type=float,
        default=trim_padding.DEFAULT_DARK_NOISE_MIN_ENTROPY_THRESHOLD,
        help=(
            "Lower local-entropy cutoff for DARK_NOISE classification "
            f"(default {trim_padding.DEFAULT_DARK_NOISE_MIN_ENTROPY_THRESHOLD})"
        ),
    )
    parser.add_argument(
        "--dark-noise-brightness-threshold",
        type=float,
        default=trim_padding.DEFAULT_DARK_NOISE_BRIGHTNESS_THRESHOLD,
        help=(
            "Maximum mean 8-bit BGR intensity for DARK_NOISE classification "
            f"(default {trim_padding.DEFAULT_DARK_NOISE_BRIGHTNESS_THRESHOLD})"
        ),
    )
    parser.add_argument(
        "--dark-noise-contrast-threshold",
        type=float,
        default=trim_padding.DEFAULT_DARK_NOISE_CONTRAST_THRESHOLD,
        help=(
            "Maximum grayscale standard deviation for DARK_NOISE classification "
            f"(default {trim_padding.DEFAULT_DARK_NOISE_CONTRAST_THRESHOLD})"
        ),
    )
    parser.add_argument(
        "--min-removable-streak-seconds",
        "--min-black-streak-seconds",
        dest="min_removable_streak_seconds",
        type=float,
        default=trim_padding.DEFAULT_MIN_REMOVABLE_STREAK_SECONDS,
        help="Minimum edge streak duration; requires at least 90 percent matching "
        f"samples in windows of this duration (default "
        f"{trim_padding.DEFAULT_MIN_REMOVABLE_STREAK_SECONDS} seconds). The legacy "
        "--min-black-streak-seconds name is also accepted",
    )
    parser.add_argument(
        "--ignore-last-seconds",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="Exclude the final interval from trailing detection and discard it "
        "with the trailing padding (default: 0)",
    )
    parser.add_argument(
        "--report-signal-types",
        action="store_true",
        help="Classify every frame in the removed intervals to report BLUE/BLACK/"
        "DARK_NOISE/STATIC "
        "(slower)",
    )
    parser.add_argument(
        "--split-on-resolution-change", action="store_true",
        help="Check the trimmed MKV and stream-copy numbered video parts only if dimensions change",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Overwrite all output files"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Only report the detected ranges and ffmpeg commands",
    )
    args = parser.parse_args(argv)
    if args.black_entropy_threshold >= args.noise_entropy_threshold:
        parser.error("--black-entropy-threshold must be lower than --noise-entropy-threshold")
    if not 0.0 <= args.black_brightness_threshold <= 255.0:
        parser.error("--black-brightness-threshold must be between 0 and 255")
    if args.dark_noise_entropy_threshold <= args.black_entropy_threshold:
        parser.error(
            "--dark-noise-entropy-threshold must be greater than "
            "--black-entropy-threshold"
        )
    if args.dark_noise_min_entropy_threshold <= args.black_entropy_threshold:
        parser.error(
            "--dark-noise-min-entropy-threshold must be greater than "
            "--black-entropy-threshold"
        )
    if args.dark_noise_min_entropy_threshold > args.dark_noise_entropy_threshold:
        parser.error(
            "--dark-noise-min-entropy-threshold must not exceed "
            "--dark-noise-entropy-threshold"
        )
    if args.dark_noise_entropy_threshold > args.noise_entropy_threshold:
        parser.error(
            "--dark-noise-entropy-threshold must not exceed "
            "--noise-entropy-threshold"
        )
    if not 0.0 <= args.dark_noise_brightness_threshold <= 255.0:
        parser.error("--dark-noise-brightness-threshold must be between 0 and 255")
    if args.dark_noise_contrast_threshold < 0.0:
        parser.error("--dark-noise-contrast-threshold must be non-negative")
    if args.min_removable_streak_seconds < 0.0:
        parser.error("--min-removable-streak-seconds must be non-negative")
    if args.ignore_last_seconds < 0.0:
        parser.error("--ignore-last-seconds must be non-negative")

    video: Path = args.video
    if not video.is_file():
        parser.error(f"File not found: {video}")
    if shutil.which("ffmpeg") is None:
        parser.error("ffmpeg was not found on PATH")
    output = args.output or video.with_name(f"{video.stem}_trimmed.mkv")
    if args.split_on_resolution_change:
        if output.suffix.lower() != ".mkv":
            parser.error("--split-on-resolution-change requires an .mkv output")
        if output.resolve() == video.resolve():
            parser.error("--output must differ from the input")
    beginning_output = video.with_name(f"{video.stem}_begin.mkv")
    ending_output = video.with_name(f"{video.stem}_end.mkv")

    first_no, first_time, last_time = trim_padding.find_content_range(
        video,
        args.threshold,
        args.noise_entropy_threshold,
        args.black_entropy_threshold,
        args.min_removable_streak_seconds,
        args.black_brightness_threshold,
        args.ignore_last_seconds,
        args.dark_noise_entropy_threshold,
        args.dark_noise_brightness_threshold,
        args.dark_noise_min_entropy_threshold,
        args.dark_noise_contrast_threshold,
    )
    start_s, end_s = trim_padding.find_keyframe_bounds(video, first_time, last_time)
    import av

    with av.open(str(video)) as container:
        duration_s = float(container.duration) / av.time_base
    seek_s = first_time
    if args.min_removable_streak_seconds > 0.0:
        leading_edge_is_confirmed = False
        if first_time >= args.min_removable_streak_seconds:
            if duration_s >= args.min_removable_streak_seconds:
                leading_window_distance = trim_padding.calculate_removable_window_distance(
                    video,
                    0.0,
                    args.min_removable_streak_seconds,
                    args.threshold,
                    args.noise_entropy_threshold,
                    args.black_entropy_threshold,
                    black_brightness_threshold=args.black_brightness_threshold,
                    dark_noise_entropy_threshold=args.dark_noise_entropy_threshold,
                    dark_noise_min_entropy_threshold=args.dark_noise_min_entropy_threshold,
                    dark_noise_brightness_threshold=args.dark_noise_brightness_threshold,
                    dark_noise_contrast_threshold=args.dark_noise_contrast_threshold,
                )
                leading_edge_is_confirmed = trim_padding.is_confirmed_removable_window(
                    leading_window_distance
                )
        elif first_time > 0.0:
            blue_confirmation_duration = min(
                first_time, trim_padding.LEADING_BLUE_CONFIRMATION_SECONDS
            )
            blue_window_distance = trim_padding.calculate_removable_window_distance(
                video,
                0.0,
                blue_confirmation_duration,
                args.threshold,
                args.noise_entropy_threshold,
                args.black_entropy_threshold,
                blue_only=True,
                black_brightness_threshold=args.black_brightness_threshold,
                dark_noise_entropy_threshold=args.dark_noise_entropy_threshold,
                dark_noise_min_entropy_threshold=args.dark_noise_min_entropy_threshold,
                dark_noise_brightness_threshold=args.dark_noise_brightness_threshold,
                dark_noise_contrast_threshold=args.dark_noise_contrast_threshold,
            )
            leading_edge_is_confirmed = trim_padding.is_confirmed_removable_window(
                blue_window_distance
            )
        if not leading_edge_is_confirmed:
            start_s = 0.0
            seek_s = 0.0

    print(
        f"* Content starts at frame #{first_no} ({first_time:.3f}s); "
        f"trailing search boundary at {last_time:.3f}s\n"
        f"* Keep range: {seek_s:.3f}s .. "
        f"{'end of file' if end_s is None else f'{end_s:.3f}s'}"
    )

    if args.report_signal_types:
        beginning_types, ending_types = trim_padding.classify_removed_areas(
            video,
            seek_s,
            end_s,
            args.threshold,
            args.noise_entropy_threshold,
            args.black_entropy_threshold,
            args.black_brightness_threshold,
            args.dark_noise_entropy_threshold,
            args.dark_noise_brightness_threshold,
            args.dark_noise_min_entropy_threshold,
            args.dark_noise_contrast_threshold,
        )
    else:
        beginning_types = ending_types = None

    report = trim_padding.describe_removed_areas(
        video, seek_s, end_s, beginning_types, ending_types
    )
    print(f"* {report}")
    print("\n", flush=True)

    command = trim_padding.build_ffmpeg_command(
        video, output, seek_s, start_s, end_s, args.overwrite
    )
    inspection_commands = trim_padding.build_inspection_clip_commands(
        video,
        beginning_output,
        ending_output,
        seek_s,
        end_s,
        duration_s,
        args.overwrite,
    )
    inspection_paths = {path.resolve() for path, _ in inspection_commands}
    if output.resolve() in inspection_paths:
        parser.error("--output must not use a *_begin.mkv or *_end.mkv inspection filename")

    print(f"* {subprocess.list2cmdline(command)}")
    if args.split_on_resolution_change:
        print(f"* Stage the trim and check decoded dimensions. Keep {output} for one size "
              f"or write numbered parts such as {output.stem}_001_720x576_PAL.mkv.")
    for inspection_path, inspection_command in inspection_commands:
        print(f"** Inspection clip {inspection_path}:")
        print(f"** {subprocess.list2cmdline(inspection_command)}")
    if args.dry_run:
        return 0

    status = 0
    failure = 2 if args.split_on_resolution_change else 1
    try:
        staging = TemporaryDirectory(dir=output.parent) if args.split_on_resolution_change else nullcontext()
        with staging as directory:
            trimmed = Path(directory) / "trim.mkv" if directory else output
            if args.split_on_resolution_change:
                result, retried = trim_padding.stage_trim(command, trimmed)
                if retried:
                    status = 1
            else:
                result = trim_padding._run_ffmpeg(command)
            if result != 0:
                return failure if args.split_on_resolution_change else result
            out_first, out_last = trim_padding.video_pts_span(trimmed)
            # Output times are shifted to start near 0. Check coverage before splitting.
            if out_last - out_first < last_time - first_time - 1e-3:
                print(
                    f"* ERROR: output video spans "
                    f"{trim_padding.format_time_difference(out_first, out_last)}, shorter than "
                    f"the content ({trim_padding.format_time_difference(first_time, last_time)}); "
                    "cut is wrong.",
                    file=sys.stderr,
                )
                return failure
            if args.split_on_resolution_change:
                from vidutils.cli.vhs_segment import report_segments

                parts = trim_padding.publish_trimmed(trimmed, output, overwrite=args.overwrite, source=video)
                status = max(status, report_segments(parts))
            else:
                print(
                    f"* Wrote {output} "
                    f"(video spans {trim_padding.format_time_difference(out_first, out_last)})"
                )
        for inspection_path, inspection_command in inspection_commands:
            inspection_result = trim_padding._run_ffmpeg(inspection_command)
            if inspection_result != 0:
                print(
                    f"** ERROR: failed to write inspection clip {inspection_path}",
                    file=sys.stderr,
                )
                return failure if args.split_on_resolution_change else inspection_result
            print(f"** Wrote inspection clip {inspection_path}")
        return status
    except (OSError, ValueError, av.error.FFmpegError) as exc:
        print(f"* ERROR: {exc}", file=sys.stderr)
        return failure
    finally:
        print(f"* {report}")


if __name__ == "__main__":
    raise SystemExit(main())
