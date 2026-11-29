"""Cut consecutive blocks defined by a video's ``.cuts.txt`` file.
The first block starts at 00:00, even if the cut list starts later.

Example:
    uv run cut_video_blocks.py input.mkv
    uv run cut_video_blocks.py input.mkv --safety 2.5

Safety margin (``--safety DURATION``):
    Keep extra footage around each cut point. The duration is applied to
    each edge: a block starts that much earlier and ends that much later.
    Use non-negative seconds (including fractions), MM:SS, or HH:MM:SS.
    The default is zero extra padding.

    For example, with cut points at 00:10, 00:20, and 00:30, a safety
    margin of 2.5 seconds expands the blocks starting at 00:10 and 00:20
    to 00:07.500–00:22.500 and 00:17.500–00:32.500 before keyframe alignment.
    Both blocks contain
    the five seconds around the shared cut point at 00:20, assuming the
    source extends past 00:32.500.

    Padding is limited by the start and end of the source. The expanded
    ranges are then aligned outward to keyframes, which can add footage
    and create overlap even with a zero safety margin.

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
from tempfile import TemporaryFile
from time import monotonic

from locate_breaks import default_cuts_file_path, parse_duration
from trim_padding import format_hms
from utils import snap_ranges_to_keyframes

TS_INPUT_EXTENSIONS = {".ts", ".m2ts", ".mts", ".trp", ".tp", ".vob"}
MPEG2_MKV_SEEK_PREROLL_S = 3.0
MPEG2_MKV_CUT_LEAD_S = 0.48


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
    """Build blocks from zero through the cut points and optional EOF."""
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

    boundaries = [0.0, *cut_points] if cut_points and cut_points[0] > 0 else cut_points
    ranges = [
        (max(0.0, start_s - safety_s), end_s + safety_s)
        for start_s, end_s in zip(boundaries, boundaries[1:])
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


def seek_block_keyframes(
    video: Path,
    block_ranges: list[tuple[float, float]],
    video_duration_s: float,
) -> list[float]:
    """Find the keyframes bracketing each distinct, safety-adjusted boundary."""
    import av

    targets = sorted(
        {start_s for start_s, _ in block_ranges}
        | {end_s for _, end_s in block_ranges if end_s < video_duration_s}
    )
    keyframes: set[float] = set()
    with av.open(str(video)) as container:
        if not container.streams.video:
            raise RuntimeError("No video stream to seek")
        stream = container.streams.video[0]
        if not stream.time_base or stream.time_base <= 0:
            raise RuntimeError("Video stream has no usable time base")

        bracket: tuple[float, float] | None = None
        for index, target_s in enumerate(targets, start=1):
            if bracket is None or not bracket[0] <= target_s <= bracket[1]:
                container.seek(
                    math.floor(target_s / float(stream.time_base)),
                    backward=True,
                    any_frame=False,
                    stream=stream,
                )
                previous_s = None
                for packet_index, packet in enumerate(container.demux(stream)):
                    if packet_index >= 20_000:
                        raise RuntimeError("Boundary probe exceeded its packet limit")
                    if not packet.is_keyframe:
                        continue
                    if packet.pts is None:
                        raise RuntimeError("Keyframe packet has no presentation timestamp")
                    # Match the six-decimal timestamps emitted by the FFprobe scan.
                    timestamp_s = round(float(packet.pts * stream.time_base), 6)
                    if previous_s is not None and timestamp_s < previous_s:
                        raise RuntimeError("Keyframe timestamps are out of order")
                    if timestamp_s >= target_s:
                        if previous_s is None and timestamp_s > target_s and target_s != 0:
                            raise RuntimeError("Seek did not find a keyframe before the boundary")
                        bracket = (
                            previous_s if previous_s is not None else target_s,
                            timestamp_s,
                        )
                        keyframes.add(timestamp_s)
                        if previous_s is not None and previous_s >= 0:
                            keyframes.add(previous_s)
                        break
                    previous_s = timestamp_s
                else:
                    if previous_s is None or previous_s < 0:
                        raise RuntimeError("Seek reached EOF without a usable keyframe")
                    keyframes.add(previous_s)
                    bracket = (previous_s, math.inf)
            print(f"Resolved {index} of {len(targets)} cut boundaries.", flush=True)
    return sorted(keyframes)


def read_video_keyframes(
    video: Path, ffprobe: str, *, video_duration_s: float | None = None
) -> list[float]:
    """Stream FFprobe keyframe timestamps and optionally report scan progress."""
    command = [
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
    ]
    keyframes: list[float] = []
    invalid_value = None
    furthest_s = 0.0
    next_update = monotonic() + 1.0
    # Keep stderr separate without a second pipe that could fill and block FFprobe.
    with TemporaryFile(mode="w+t") as stderr:
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=stderr, text=True
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                value = line.split(",", maxsplit=1)[0].strip()
                if not value:
                    continue
                try:
                    timestamp_s = float(value)
                except ValueError:
                    if invalid_value is None:
                        invalid_value = value
                    continue
                if not math.isfinite(timestamp_s) or timestamp_s < 0:
                    continue
                keyframes.append(timestamp_s)
                furthest_s = max(furthest_s, timestamp_s)
                if video_duration_s is not None and monotonic() >= next_update:
                    position_s = min(furthest_s, video_duration_s)
                    percent = min(99, int(100 * position_s / video_duration_s))
                    print(
                        f"Scanning keyframes: ~{percent}% "
                        f"({format_block_time(position_s)} / "
                        f"{format_block_time(video_duration_s)})",
                        flush=True,
                    )
                    next_update = monotonic() + 1.0
            returncode = process.wait()
        if returncode != 0:
            stderr.seek(0)
            raise RuntimeError(
                f"ffprobe could not read keyframes from {video}: {stderr.read().strip()}"
            )
    if invalid_value is not None:
        raise RuntimeError(
            f"ffprobe returned an invalid keyframe timestamp for {video}: "
            f"{invalid_value!r}"
        )
    if not keyframes:
        raise RuntimeError(f"ffprobe found no video keyframes in {video}")
    return sorted(set(keyframes))


def read_stream_codec(video: Path, ffprobe: str, selector: str) -> str:
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            selector,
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
            f"ffprobe could not inspect stream {selector} of {video}: "
            f"{result.stderr.strip()}"
        )
    return next(
        (line.strip().lower() for line in result.stdout.splitlines() if line.strip()),
        "",
    )


def needs_aac_adts_filter(video: Path, ffprobe: str) -> bool:
    """Mirror the stabilizer's AAC transport-stream compatibility check."""
    return (
        video.suffix.lower() in TS_INPUT_EXTENSIONS
        and read_stream_codec(video, ffprobe, "a:0") == "aac"
    )


def build_ffmpeg_command(
    video: Path,
    output: Path,
    start_s: float,
    end_s: float,
    *,
    overwrite: bool,
    aac_adts_filter: bool = False,
    dts_preroll: bool = False,
) -> list[str]:
    """Build a stream-copy segment command with the attached stabilizer flags."""
    if start_s < 0 or end_s <= start_s:
        raise ValueError("block range must satisfy 0 <= start_s < end_s")

    input_start_s = start_s
    output_limits = []
    if dts_preroll and start_s > 0:
        # Read earlier packets so FFmpeg can reconstruct DTS across the MPEG-2
        # GOP boundary. The early output threshold leaves room for stream copy
        # to choose a keyframe without dropping the intended opening footage.
        input_start_s = max(0.0, start_s - MPEG2_MKV_SEEK_PREROLL_S)
        output_start_s = max(0.0, start_s - MPEG2_MKV_CUT_LEAD_S)
        output_limits = [
            "-ss", f"{output_start_s - input_start_s:.6f}",
            "-t", f"{end_s - output_start_s:.6f}",
        ]
    # An explicit -ss 0 still seeks. On the China Beach MPEG-2 MKV, that
    # lost the first packet's correct DTS and caused two backward jumps.
    # Read from the beginning whenever the input seek would be zero.
    input_seek = ["-ss", f"{input_start_s:.6f}"] if input_start_s > 0 else []
    input_limits = [] if output_limits else ["-t", f"{end_s - start_s:.6f}"]

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-stats",
        "-y" if overwrite else "-n",
        *input_seek,
        *input_limits,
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
        *output_limits,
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
        help=(
            "Start each block earlier and end it later by this amount per edge "
            "before keyframe alignment. Adjacent blocks overlap by twice the "
            "margin where source footage is available, and keyframe alignment "
            "can add more. Use non-negative seconds (including fractions), "
            "MM:SS, or HH:MM:SS (default: 0)."
        ),
    )
    parser.add_argument(
        "--no-dts-preroll",
        action="store_true",
        help="Disable the early seek used to reduce DTS warnings on MPEG-2 MKV cuts",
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
    started_at = monotonic()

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
    print(
        f"Found {len(cut_points)} cut point{'s' if len(cut_points) != 1 else ''} "
        f"in {cuts_file}.",
        flush=True,
    )
    try:
        block_ranges = build_block_ranges(
            cut_points,
            args.safety,
            video_duration_s=video_duration_s,
        )
        print("Block lengths before safety padding and keyframe alignment:")
        unpadded_ranges = build_block_ranges(cut_points, video_duration_s=video_duration_s)
        for index, (start_s, end_s) in enumerate(unpadded_ranges, start=1):
            print(f"  Block {index}: {format_block_time(end_s - start_s)}")
        print("Seeking keyframes around cut boundaries...", flush=True)
        try:
            keyframes = seek_block_keyframes(args.video, block_ranges, video_duration_s)
            block_ranges = snap_ranges_to_keyframes(
                block_ranges, keyframes, video_duration_s=video_duration_s
            )
        except (ImportError, OSError, ValueError, RuntimeError) as error:
            print(f"Targeted keyframe lookup failed ({error}). Scanning source...", flush=True)
            keyframes = read_video_keyframes(
                args.video, ffprobe, video_duration_s=video_duration_s
            )
            print(f"Keyframe scan complete. Found {len(keyframes)} keyframes.", flush=True)
            block_ranges = snap_ranges_to_keyframes(
                block_ranges, keyframes, video_duration_s=video_duration_s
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
        aac_adts_filter = needs_aac_adts_filter(args.video, ffprobe)
        dts_preroll = (
            not args.no_dts_preroll
            and args.video.suffix.lower() == ".mkv"
            and read_stream_codec(args.video, ffprobe, "v:0") == "mpeg2video"
        )
    except RuntimeError as error:
        parser.error(str(error))

    for index, ((start_s, end_s), output) in enumerate(
        zip(block_ranges, outputs), start=1
    ):
        command = build_ffmpeg_command(
            args.video,
            output,
            start_s,
            end_s,
            overwrite=args.overwrite,
            aac_adts_filter=aac_adts_filter,
            dts_preroll=dts_preroll,
        )
        label = "Block" if args.dry_run else "Writing block"
        print(
            f"\n{label} {index} of {len(outputs)}: {format_block_time(start_s)} to "
            f"{format_block_time(end_s)} "
            f"(length {format_block_time(end_s - start_s)}) -> {output}",
            flush=True,
        )
        if args.dry_run:
            print(subprocess.list2cmdline(command))
            continue

        result = subprocess.run(command, check=False)
        if result.returncode != 0:
            print(
                f"FFmpeg failed for block {index} of {len(outputs)} with exit code "
                f"{result.returncode}"
            )
            return result.returncode

    if not args.dry_run:
        elapsed = format_block_time(monotonic() - started_at)
        print(f"Finished writing {len(outputs)} block(s) in {elapsed}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
