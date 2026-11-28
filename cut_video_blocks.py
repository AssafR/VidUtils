"""Cut consecutive blocks defined by a video's ``.cuts.txt`` file.

Example:
    uv run cut_video_blocks.py input.mkv
    uv run cut_video_blocks.py input.mkv --safety 2.5

Output naming:
    For an input named ``recording.mkv``, the first three blocks are written
    beside it as ``recording_00.mkv``, ``recording_01.mkv``, and
    ``recording_02.mkv``. Numbering starts at zero by default and uses
    two-digit zero-padding (the format is ``_{index:02d}``). Use
    ``--start-index 1`` for ``recording_01.mkv``, ``recording_02.mkv``, and
    so on. The width is a minimum, so block 100 is named
    ``recording_100.mkv`` rather than being truncated.
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
from pathlib import Path

from cut_at_break import default_cuts_file_path, parse_duration
from trim_padding import format_hms
from utils import snap_ranges_to_keyframes

TS_INPUT_EXTENSIONS = {".ts", ".m2ts", ".mts", ".trp", ".tp", ".vob"}


def format_block_time(seconds: float) -> str:
    """Format a block boundary as HH:MM:SS without fractional seconds."""
    return format_hms(seconds).split(".", maxsplit=1)[0]


def read_cut_points(cuts_file: Path) -> list[float]:
    """Read ascending HH:MM:SS.sss points, also accepting legacy seconds."""
    if not cuts_file.is_file():
        raise ValueError(f"Cut-points file not found: {cuts_file}")

    cut_points: list[float] = []
    for line_number, line in enumerate(
        cuts_file.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        value = line.strip()
        if not value:
            continue
        try:
            timestamp_s = parse_duration(value)
        except argparse.ArgumentTypeError as error:
            raise ValueError(
                f"{cuts_file}:{line_number}: invalid cut timestamp {value!r}: {error}"
            ) from error
        if cut_points and timestamp_s <= cut_points[-1]:
            raise ValueError(
                f"{cuts_file}:{line_number}: cut timestamps must be strictly increasing"
            )
        cut_points.append(timestamp_s)
    return cut_points


def build_block_ranges(
    cut_points: list[float],
    safety_s: float = 0.0,
    *,
    video_duration_s: float | None = None,
) -> list[tuple[float, float]]:
    """Build adjacent intervals plus the final cut-to-EOF interval."""
    if not math.isfinite(safety_s) or safety_s < 0:
        raise ValueError("safety_s must be finite and non-negative")
    if any(
        not math.isfinite(point) or point < 0
        for point in cut_points
    ):
        raise ValueError("cut points must be finite and non-negative")
    if any(right <= left for left, right in zip(cut_points, cut_points[1:])):
        raise ValueError("cut points must be strictly increasing")
    if video_duration_s is not None and (
        not math.isfinite(video_duration_s) or video_duration_s < 0
    ):
        raise ValueError("video_duration_s must be finite and non-negative")
    if video_duration_s is not None and cut_points and video_duration_s <= cut_points[-1]:
        raise ValueError("video duration must be after the last cut point")

    ranges = [
        (max(0.0, start_s - safety_s), end_s + safety_s)
        for start_s, end_s in zip(cut_points, cut_points[1:])
    ]
    if video_duration_s is not None and cut_points:
        ranges.append(
            (
                max(0.0, cut_points[-1] - safety_s),
                video_duration_s + safety_s,
            )
        )
    return ranges


def read_video_duration(video: Path, ffprobe: str) -> float:
    """Read the source duration in seconds using FFprobe."""
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nokey=1:noprint_wrappers=1",
            "--",
            str(video),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ffprobe could not read the duration of {video}: "
            f"{result.stderr.strip()}"
        )
    try:
        duration_s = float(result.stdout.strip())
    except ValueError as error:
        raise RuntimeError(
            f"ffprobe returned an invalid duration for {video}: "
            f"{result.stdout.strip()!r}"
        ) from error
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise RuntimeError(
            f"ffprobe returned a non-positive duration for {video}: "
            f"{duration_s!r}"
        )
    return duration_s


def read_video_keyframes(video: Path, ffprobe: str) -> list[float]:
    """Read video keyframe timestamps in seconds using FFprobe."""
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-skip_frame",
            "nokey",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "csv=p=0",
            "--",
            str(video),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ffprobe could not read keyframes from {video}: "
            f"{result.stderr.strip()}"
        )
    keyframes: list[float] = []
    for line in result.stdout.splitlines():
        value = line.split(",", maxsplit=1)[0].strip()
        if not value:
            continue
        try:
            timestamp_s = float(value)
        except ValueError as error:
            raise RuntimeError(
                f"ffprobe returned an invalid keyframe timestamp for {video}: "
                f"{value!r}"
            ) from error
        if math.isfinite(timestamp_s) and timestamp_s >= 0:
            keyframes.append(timestamp_s)
    if not keyframes:
        raise RuntimeError(f"ffprobe found no video keyframes in {video}")
    return sorted(set(keyframes))


def needs_aac_adts_filter(video: Path, ffprobe: str) -> bool:
    """Mirror the stabilizer's AAC transport-stream compatibility check."""
    if video.suffix.lower() not in TS_INPUT_EXTENSIONS:
        return False
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "default=nokey=1:noprint_wrappers=1",
            "--",
            str(video),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ffprobe could not inspect the first audio stream of {video}: "
            f"{result.stderr.strip()}"
        )
    first_audio_codec = next(
        (line.strip().lower() for line in result.stdout.splitlines() if line.strip()),
        "",
    )
    return first_audio_codec == "aac"


def build_ffmpeg_command(
    video: Path,
    output: Path,
    start_s: float,
    end_s: float,
    *,
    overwrite: bool,
    aac_adts_filter: bool = False,
) -> list[str]:
    """Build a stream-copy segment command with the attached stabilizer flags."""
    if start_s < 0 or end_s <= start_s:
        raise ValueError("block range must satisfy 0 <= start_s < end_s")

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-stats",
        "-y" if overwrite else "-n",
        "-ss",
        f"{start_s:.6f}",
        "-t",
        f"{end_s - start_s:.6f}",
        "-fflags",
        "+genpts",
        "-err_detect",
        "ignore_err",
        "-probesize",
        "100M",
        "-analyzeduration",
        "100M",
        "-ignore_unknown",
        "-copy_unknown",
        "-i",
        str(video),
        "-map",
        "0",
        "-map_metadata",
        "0",
        "-map_chapters",
        "0",
        "-c",
        "copy",
        "-start_at_zero",
        "-max_interleave_delta",
        "0",
    ]
    if aac_adts_filter:
        command.extend(["-bsf:a", "aac_adtstoasc"])
    command.append(str(output))
    return command


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0] if __doc__ else None
    )
    parser.add_argument(    "video", type=Path, help="Source video with a matching .cuts.txt file"
    )
    parser.add_argument(
    "--cuts-file",
    type=Path,
    help="Cut-points input path (default: {video-stem}.cuts.txt beside the video)",)
    parser.add_argument(
        "--safety",
        type=parse_duration,
        default=0.0,
        metavar="DURATION",
        help="Extend both ends of each block by this amount (seconds, MM:SS, or HH:MM:SS; default 0)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Overwrite existing block outputs named "
            "{video-stem}_00.mkv, {video-stem}_01.mkv, etc."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the FFmpeg commands without running them",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        metavar="N",
        help="First output filename index (default: 0)",
    )
    args = parser.parse_args(argv)

    if not args.video.is_file():
        parser.error(f"Source video not found: {args.video}")
    if args.start_index < 0:
        parser.error("--start-index must be non-negative")
    cuts_file = args.cuts_file or default_cuts_file_path(args.video)
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        parser.error("ffprobe was not found on PATH; it is required to find the video end")
    try:
        video_duration_s = read_video_duration(args.video, ffprobe)
    except RuntimeError as error:
        parser.error(str(error))
    try:
        cut_points = read_cut_points(cuts_file)
    except ValueError as error:
        parser.error(str(error))
    if not cut_points:
        parser.error(f"At least one cut point is required in {cuts_file}")
    try:
        block_ranges = build_block_ranges(
            cut_points,
            args.safety,
            video_duration_s=video_duration_s,
        )
        keyframes = read_video_keyframes(args.video, ffprobe)
        block_ranges = snap_ranges_to_keyframes(
            block_ranges,
            keyframes,
            video_duration_s=video_duration_s,
        )
    except ValueError as error:
        parser.error(str(error))
    except RuntimeError as error:
        parser.error(str(error))

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        parser.error("ffmpeg was not found on PATH")

    outputs = [
        args.video.with_name(
            f"{args.video.stem}_{args.start_index + index:02d}.mkv"
        )
        for index in range(len(block_ranges))
    ]
    if not args.overwrite and not args.dry_run:
        existing_outputs = [output for output in outputs if output.exists()]
        if existing_outputs:
            parser.error(
                "Output file(s) already exist; use --overwrite to replace them: "
                + ", ".join(str(path) for path in existing_outputs)
            )

    try:
        aac_adts_filter = (
            needs_aac_adts_filter(args.video, ffprobe)
            if ffprobe is not None
            else False
        )
    except RuntimeError as error:
        parser.error(str(error))

    for index, ((start_s, end_s), output) in enumerate(
        zip(block_ranges, outputs)
    ):
        command = build_ffmpeg_command(
            args.video,
            output,
            start_s,
            end_s,
            overwrite=args.overwrite,
            aac_adts_filter=aac_adts_filter,
        )
        print(
            f"Block {index:02d}: {format_block_time(start_s)} to "
            f"{format_block_time(end_s)} -> {output}"
        )
        if args.dry_run:
            print(subprocess.list2cmdline(command))
            continue

        print(f"Current output: {output}", flush=True)
        result = subprocess.run(command, check=False)
        if result.returncode != 0:
            print(
                f"FFmpeg failed for block {index:02d} with exit code "
                f"{result.returncode}"
            )
            return result.returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
