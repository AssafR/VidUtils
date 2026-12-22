"""Cut consecutive blocks defined by a video's ``.cuts.txt`` file.
The first block starts at 00:00, even if the cut list starts later."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

from vidutils.breaks import cut_video_blocks
from vidutils.breaks.locate_breaks import default_cuts_file_path
from vidutils.core.time_utils import parse_duration
from vidutils.core.utils import snap_ranges_to_keyframes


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
    started_at = cut_video_blocks.monotonic()

    if not args.video.is_file():
        parser.error(f"Source video not found: {args.video}")
    if args.start_index < 0:
        parser.error("--start-index must be non-negative")
    cuts_file = args.cuts_file or default_cuts_file_path(args.video)
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        parser.error("ffprobe was not found on PATH; it is required to find the video end")
    try:
        video_duration_s = cut_video_blocks.read_video_duration(args.video, ffprobe)
    except RuntimeError as error:
        parser.error(str(error))
    try:
        cut_points = cut_video_blocks.read_cut_points(cuts_file)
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
        block_ranges = cut_video_blocks.build_block_ranges(
            cut_points,
            args.safety,
            video_duration_s=video_duration_s,
        )
        print("Block lengths before safety padding and keyframe alignment:")
        unpadded_ranges = cut_video_blocks.build_block_ranges(cut_points, video_duration_s=video_duration_s)
        for index, (start_s, end_s) in enumerate(unpadded_ranges, start=1):
            print(f"  Block {index}: {cut_video_blocks.format_block_time(end_s - start_s)}")
        print("Seeking keyframes around cut boundaries...", flush=True)
        try:
            keyframes = cut_video_blocks.seek_block_keyframes(args.video, block_ranges, video_duration_s)
            block_ranges = snap_ranges_to_keyframes(
                block_ranges, keyframes, video_duration_s=video_duration_s
            )
        except (ImportError, OSError, ValueError, RuntimeError) as error:
            print(f"Targeted keyframe lookup failed ({error}). Scanning source...", flush=True)
            keyframes = cut_video_blocks.read_video_keyframes(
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
        aac_adts_filter = cut_video_blocks.needs_aac_adts_filter(args.video, ffprobe)
        dts_preroll = (
            not args.no_dts_preroll
            and args.video.suffix.lower() == ".mkv"
            and cut_video_blocks.read_stream_codec(args.video, ffprobe, "v:0") == "mpeg2video"
        )
    except RuntimeError as error:
        parser.error(str(error))

    for index, ((start_s, end_s), output) in enumerate(
        zip(block_ranges, outputs), start=1
    ):
        command = cut_video_blocks.build_ffmpeg_command(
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
            f"\n{label} {index} of {len(outputs)}: {cut_video_blocks.format_block_time(start_s)} to "
            f"{cut_video_blocks.format_block_time(end_s)} "
            f"(length {cut_video_blocks.format_block_time(end_s - start_s)}) -> {output}",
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
        elapsed = cut_video_blocks.format_block_time(cut_video_blocks.monotonic() - started_at)
        print(f"Finished writing {len(outputs)} block(s) in {elapsed}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
