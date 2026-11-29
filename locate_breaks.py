"""Find repeated reference-image matches in a video and report their timestamps.

This is a timestamp-only helper; it does not cut or write video files.

Example:
    uv run locate_breaks.py input.mkv --reference logo.png --skip-ahead 25:30
    uv run locate_breaks.py input.mkv --reference "reference images/logo*.png" --skip-ahead 25:30

Use double quotes around wildcard patterns in Windows CMD. CMD passes the
pattern as one argument, and this script expands it to matching files.
"""

from __future__ import annotations

import argparse
import glob
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence, TextIO

import cv2
import numpy as np

from save_frame_from_file import _load_reference_bgr
from trim_padding import format_hms
from utils import (
    EtaTqdm,
    RESIZE_DIM_FOR_MSE,
    calculate_mse_between_frames,
    prepare_mse_comparison_box,
)

DEFAULT_MSE_THRESHOLD = 600.0
DEFAULT_SAMPLE_INTERVAL_SECONDS = 0.1
DEFAULT_MATCH_WINDOW_SECONDS = 30.0
MIN_FINAL_BLOCK_SECONDS = 30.0
DEFAULT_MAX_PIXEL_SHIFT = 4
DEFAULT_BOUNDED_NORMALIZE_LUMINANCE = True
SUPPORTED_LUMA_FORMATS = {
    "yuv420p", "yuv422p", "yuv444p",
    "yuvj420p", "yuvj422p", "yuvj444p",
}
LIMITED_LUMA_TO_FULL = np.clip(
    np.rint((np.arange(256) - 16) * (255 / 219)), 0, 255
).astype(np.uint8)


def prepare_video_comparison_box(
    frame, *, use_bgr: bool = False, reformatter=None
) -> np.ndarray:
    """Prefer direct luma, with BGR-derived grayscale available for compatibility."""
    pixel_format = getattr(getattr(frame, "format", None), "name", None)
    if use_bgr or pixel_format not in SUPPORTED_LUMA_FORMATS:
        if reformatter is None:
            from av.video.reformatter import VideoReformatter

            reformatter = VideoReformatter()
        bgr_frame = reformatter.reformat(frame, format="bgr24")
        return prepare_mse_comparison_box(bgr_frame.to_ndarray())

    luma_plane = frame.planes[0]
    height, width = frame.height, frame.width
    luma = np.ndarray(
        (height, width), dtype=np.uint8, buffer=luma_plane,
        strides=(luma_plane.line_size, 1),
    )
    center = luma[height // 4:3 * height // 4, width // 4:3 * width // 4]
    # FFmpeg uses 1 for limited (MPEG) range and 2 for full (JPEG) range.
    color_range = frame.color_range
    if color_range == 1 or (color_range != 2 and not pixel_format.startswith("yuvj")):
        center = LIMITED_LUMA_TO_FULL[center]
    return cv2.resize(center, RESIZE_DIM_FOR_MSE).astype(np.float32)


def format_clock(seconds: float) -> str:
    """Format seconds as HH:MM:SS without fractional seconds."""
    return format_hms(round(seconds)).split(".", maxsplit=1)[0]


def format_cut_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS.sss, rounded to the nearest millisecond."""
    total_milliseconds = round(seconds * 1000)
    hours, remainder = divmod(total_milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return (
        f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}."
        f"{milliseconds:03d}"
    )


def progress_bar_format(duration_s: float | None) -> str:
    if duration_s is None:
        return (
            "{desc}: {bar:16}| {n:.0f}s "
            "[{elapsed}{postfix}]"
        )
    count_width = len(f"{round(duration_s):.0f}")
    return (
        f"{{desc}}: {{percentage:4.1f}}%|{{bar:16}}| "
        f"{{n:0{count_width}.0f}}/{{total:0{count_width}.0f}}s "
        "[{elapsed}{postfix}]"
    )


@dataclass(frozen=True)
class ReferenceMatch:
    timestamp_s: float
    reference: Path
    distance: float


def write_cut_point(output: TextIO, match: ReferenceMatch) -> None:
    """Write and flush one millisecond-precision cut timestamp."""
    output.write(f"{format_cut_timestamp(match.timestamp_s)}\n")
    output.flush()


def default_cuts_file_path(video: Path) -> Path:
    """Return the default cuts-list path shared by the matcher and block cutter."""
    return video.with_suffix(".cuts.txt")


def match_interval_seconds(matches: Sequence[ReferenceMatch], timestamp_s: float) -> float:
    """Return the interval from the previous cut, or from the video start."""
    previous_s = matches[-1].timestamp_s if matches else 0.0
    return max(0.0, timestamp_s - previous_s)


def calculate_shift_tolerant_mse(
    frame_bgr: np.ndarray,
    reference_bgr: np.ndarray,
    max_pixel_shift: int,
    *,
    distance_method: Callable[[np.ndarray, np.ndarray], float] = (
        calculate_mse_between_frames
    ),
) -> float:
    """Return the lowest MSE across H/W reference shifts within the bound."""
    if max_pixel_shift < 0:
        raise ValueError("max_pixel_shift must be non-negative")
    return min(
        float(
            distance_method(
                frame_bgr,
                np.roll(
                    reference_bgr,
                    shift=(vertical_shift, horizontal_shift),
                    axis=(0, 1),
                ),
            )
        )
        for vertical_shift in range(-max_pixel_shift, max_pixel_shift + 1)
        for horizontal_shift in range(-max_pixel_shift, max_pixel_shift + 1)
    )


@dataclass
class PreparedReference:
    boxes: np.ndarray
    means: np.ndarray
    centered: np.ndarray
    variances: np.ndarray

    @classmethod
    def from_boxes(cls, boxes: np.ndarray) -> PreparedReference:
        means = boxes.mean(axis=(1, 2), keepdims=True)
        centered = boxes - means
        variances = (centered ** 2).mean(axis=(1, 2), keepdims=True)
        return cls(boxes, means, centered, variances)

    def minimum_mse(self, frame_box: np.ndarray, normalize_luminance: bool) -> float:
        if not normalize_luminance:
            return float(((self.boxes - frame_box) ** 2).mean(axis=(1, 2)).min())

        frame_mean = frame_box.mean()
        frame_std = frame_box.std()
        if frame_std <= 1e-6:
            return math.inf
        valid_variance = self.variances > 1e-6
        variance = np.where(valid_variance, self.variances, 1.0)
        covariance = (self.centered * (frame_box - frame_mean)).mean(
            axis=(1, 2), keepdims=True
        )
        valid = valid_variance & (covariance / (frame_std * np.sqrt(variance)) >= 0.85)
        if not valid.any():
            return math.inf
        mask = valid[:, 0, 0]
        gain = np.clip(covariance[mask] / variance[mask], 0.7, 1.3)
        offset = np.clip(frame_mean - gain * self.means[mask], -20.0, 20.0)
        differences = gain * self.boxes[mask] + offset - frame_box
        return float((differences ** 2).mean(axis=(1, 2)).min())


def parse_duration(value: str) -> float:
    """Parse seconds, MM:SS, or HH:MM:SS into seconds."""
    try:
        parts = [float(part) for part in value.split(":")]
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"invalid duration {value!r}; use seconds, MM:SS, or HH:MM:SS"
        ) from error

    if (
        len(parts) not in (1, 2, 3)
        or any(not math.isfinite(part) or part < 0 for part in parts)
    ):
        raise argparse.ArgumentTypeError(
            f"invalid duration {value!r}; use seconds, MM:SS, or HH:MM:SS"
        )
    if len(parts) == 1:
        return parts[0]
    if parts[-1] >= 60 or (len(parts) == 3 and parts[-2] >= 60):
        raise argparse.ArgumentTypeError(
            f"invalid duration {value!r}; minutes and seconds must be below 60"
        )
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def find_reference_matches(
    video: Path,
    references: Sequence[Path],
    *,
    skip_ahead_s: float,
    match_window_s: float = DEFAULT_MATCH_WINDOW_SECONDS,
    mse_threshold: float = DEFAULT_MSE_THRESHOLD,
    sample_interval_s: float = DEFAULT_SAMPLE_INTERVAL_SECONDS,
    max_pixel_shift: int = DEFAULT_MAX_PIXEL_SHIFT,
    bounded_normalize_luminance: bool = DEFAULT_BOUNDED_NORMALIZE_LUMINANCE,
    use_bgr: bool = False,
    start_at_s: float = 0.0,
    stop_at_s: float | None = None,
    max_matches: int | None = None,
    on_match: Callable[[ReferenceMatch], None] | None = None,
    distance_method: Callable[[np.ndarray, np.ndarray], float] = (
        calculate_mse_between_frames
    ),
) -> list[ReferenceMatch]:
    """Keep the last sampled match in each fixed window opened by a first hit.

    Frames are compared with the existing center-cropped grayscale MSE metric.
    A frame matches if its distance to any reference is at or below the
    threshold. Timestamps are relative to the video stream. Once a window
    closes, call ``on_match`` with its selected hit and skip ahead from that hit.
    Omit cuts that would leave less than 30 seconds before a known EOF.
    """
    if not references:
        raise ValueError("at least one reference image is required")
    if not math.isfinite(skip_ahead_s) or skip_ahead_s <= 0:
        raise ValueError("skip_ahead_s must be greater than zero")
    if not math.isfinite(match_window_s) or match_window_s < 0:
        raise ValueError("match_window_s must be finite and non-negative")
    if not math.isfinite(mse_threshold) or mse_threshold < 0:
        raise ValueError("mse_threshold must be non-negative")
    if not math.isfinite(sample_interval_s) or sample_interval_s <= 0:
        raise ValueError("sample_interval_s must be greater than zero")
    if max_pixel_shift < 0:
        raise ValueError("max_pixel_shift must be non-negative")
    if not math.isfinite(start_at_s) or start_at_s < 0:
        raise ValueError("start_at_s must be finite and non-negative")
    if stop_at_s is not None and (
        not math.isfinite(stop_at_s) or stop_at_s <= start_at_s
    ):
        raise ValueError("stop_at_s must be greater than start_at_s")
    if max_matches is not None and max_matches <= 0:
        raise ValueError("max_matches must be greater than zero")

    use_prepared_comparison = distance_method is calculate_mse_between_frames
    if use_prepared_comparison:
        reference_images = []
        for reference in references:
            reference_box = prepare_mse_comparison_box(
                _load_reference_bgr(reference)
            )
            shifted_boxes = [
                np.roll(
                    reference_box,
                    shift=(vertical_shift, horizontal_shift),
                    axis=(0, 1),
                )
                for vertical_shift in range(-max_pixel_shift, max_pixel_shift + 1)
                for horizontal_shift in range(
                    -max_pixel_shift, max_pixel_shift + 1
                )
            ]
            reference_images.append(
                (reference, PreparedReference.from_boxes(np.stack(shifted_boxes)))
            )
    else:
        reference_images = [
            (reference, _load_reference_bgr(reference)) for reference in references
        ]
    import av
    from av.video.reformatter import VideoReformatter

    # A shared converter avoids initializing FFmpeg's conversion context for
    # every decoded frame when BGR is requested or direct luma is unavailable.
    reformatter = VideoReformatter()

    matches: list[ReferenceMatch] = []
    next_search_s = start_at_s
    next_sample_s = start_at_s
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        if stream.time_base is None:
            raise ValueError("video stream has no time base")
        time_base = float(stream.time_base)
        origin = (stream.start_time or 0) * time_base
        duration_s = None
        if stream.duration is not None:
            stream_duration_s = float(stream.duration * time_base)
            if math.isfinite(stream_duration_s) and stream_duration_s > 0:
                duration_s = stream_duration_s
        end_of_file_s = duration_s
        if container.duration is not None:
            container_duration_s = float(container.duration) / av.time_base
            if math.isfinite(container_duration_s) and container_duration_s > 0:
                # The block cutter uses container duration for its final block.
                end_of_file_s = container_duration_s
                if duration_s is None:
                    duration_s = container_duration_s

        last_progress_s = 0.0
        completed_scan = True
        with EtaTqdm(
            total=duration_s,
            desc="Scanning",
            unit="s",
            bar_format=progress_bar_format(duration_s),
        ) as progress:
            def record_match(match: ReferenceMatch) -> None:
                cut_s = round(match.timestamp_s * 1000) / 1000
                if end_of_file_s is not None and cut_s > end_of_file_s - MIN_FINAL_BLOCK_SECONDS:
                    return
                matches.append(match)
                if on_match is not None:
                    on_match(match)
                progress.set_postfix(
                    now=format_clock(match.timestamp_s),
                    hits=len(matches),
                    cut=format_clock(match.timestamp_s),
                    length=format_clock(
                        match_interval_seconds(matches[:-1], match.timestamp_s)
                    ),
                    refresh=False,
                )

            frames = iter(container.decode(stream))
            seek_to_s: float | None = start_at_s if start_at_s > 0 else None
            seek_target_s: float | None = None
            last_seek_display_s: float | None = None
            pending_match: ReferenceMatch | None = None
            window_end_s = 0.0
            while True:
                if seek_to_s is not None:
                    if duration_s is not None and seek_to_s >= duration_s:
                        progress.advance_skipped(
                            max(0.0, duration_s - last_progress_s)
                        )
                        break

                    progress.advance_skipped(
                        max(0.0, seek_to_s - last_progress_s),
                        refresh=False,
                    )
                    last_progress_s = max(last_progress_s, seek_to_s)
                    progress.set_postfix(
                        now=format_clock(seek_to_s),
                        hits=len(matches),
                        cut=(
                            format_clock(matches[-1].timestamp_s)
                            if matches
                            else "none"
                        ),
                        length=(
                            format_clock(
                                match_interval_seconds(
                                    matches[:-1], matches[-1].timestamp_s
                                )
                            )
                            if matches
                            else "none"
                        ),
                        skip=format_clock(seek_to_s),
                        seeking=f"to {format_clock(seek_to_s)}",
                        refresh=True,
                    )
                    target_pts = round((seek_to_s + origin) / time_base)
                    container.seek(
                        target_pts,
                        backward=True,
                        any_frame=False,
                        stream=stream,
                    )
                    frames = iter(container.decode(stream))
                    seek_target_s = seek_to_s
                    last_seek_display_s = None
                    seek_to_s = None

                try:
                    frame = next(frames)
                except StopIteration:
                    break
                if frame.pts is None:
                    continue
                timestamp_s = frame.pts * time_base - origin
                if stop_at_s is not None and timestamp_s >= stop_at_s:
                    completed_scan = False
                    break
                if pending_match is not None and timestamp_s > window_end_s:
                    selected = pending_match
                    pending_match = None
                    record_match(selected)
                    if max_matches is not None and len(matches) >= max_matches:
                        completed_scan = False
                        break
                    next_search_s = selected.timestamp_s + skip_ahead_s
                    if next_search_s > timestamp_s:
                        seek_to_s = next_search_s
                        continue
                if timestamp_s < next_search_s or timestamp_s < next_sample_s:
                    if (
                        seek_target_s is not None
                        and timestamp_s < seek_target_s
                        and (
                            last_seek_display_s is None
                            or timestamp_s - last_seek_display_s >= 1.0
                        )
                    ):
                        progress.set_postfix(
                            now=format_clock(seek_target_s),
                            hits=len(matches),
                            cut=(
                                format_clock(matches[-1].timestamp_s)
                                if matches
                                else "none"
                            ),
                            seeking=(
                                f"{format_clock(timestamp_s)} -> "
                                f"{format_clock(seek_target_s)}"
                            ),
                            refresh=True,
                        )
                        last_seek_display_s = timestamp_s
                    continue

                seek_target_s = None
                progress.update(max(0.0, timestamp_s - last_progress_s))
                last_progress_s = max(last_progress_s, timestamp_s)
                progress.set_postfix(
                    now=format_clock(timestamp_s),
                    hits=len(matches),
                    cut=(
                        format_clock(matches[-1].timestamp_s)
                        if matches
                        else "none"
                    ),
                    length=(
                        format_clock(
                            match_interval_seconds(
                                matches[:-1], matches[-1].timestamp_s
                            )
                        )
                        if matches
                        else "none"
                    ),
                    refresh=False,
                )
                if use_prepared_comparison:
                    frame_box = prepare_video_comparison_box(
                        frame, use_bgr=use_bgr, reformatter=reformatter
                    )
                else:
                    image = frame.to_ndarray(format="bgr24")
                best_match: tuple[Path, float] | None = None
                for reference, reference_image in reference_images:
                    if use_prepared_comparison:
                        distance = reference_image.minimum_mse(
                            frame_box, bounded_normalize_luminance
                        )
                    else:
                        distance = float(distance_method(image, reference_image))
                    if distance <= mse_threshold and (
                        best_match is None or distance < best_match[1]
                    ):
                        best_match = (reference, distance)

                next_sample_s = timestamp_s + sample_interval_s
                if best_match is None:
                    continue

                reference, distance = best_match
                match = ReferenceMatch(timestamp_s, reference, distance)
                if match_window_s > 0:
                    if pending_match is None:
                        window_end_s = timestamp_s + match_window_s
                    pending_match = match
                    continue
                record_match(match)
                if max_matches is not None and len(matches) >= max_matches:
                    completed_scan = False
                    break
                next_search_s = timestamp_s + skip_ahead_s
                next_sample_s = max(next_sample_s, next_search_s)
                seek_to_s = next_search_s

            if pending_match is not None:
                record_match(pending_match)
            if duration_s is not None:
                if completed_scan:
                    progress.update(max(0.0, duration_s - last_progress_s))
                # Keep the numeric total available for tqdm's final display.
                progress.total = duration_s

    return matches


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
        type=parse_duration,
        required=True,
        metavar="DURATION",
        help="Resume searching at least this long after each selected match (seconds, MM:SS, or HH:MM:SS)",
    )
    parser.add_argument(
        "--match-window",
        type=parse_duration,
        default=DEFAULT_MATCH_WINDOW_SECONDS,
        metavar="DURATION",
        help=(
            "Keep the last match within this duration after the first hit "
            "(seconds, MM:SS, or HH:MM:SS; default 30 seconds; 0 keeps the first hit)"
        ),
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_MSE_THRESHOLD,
        help=f"Maximum grayscale MSE for a match (default {DEFAULT_MSE_THRESHOLD})",
    )
    parser.add_argument(
        "--sample-interval",
        type=float,
        default=DEFAULT_SAMPLE_INTERVAL_SECONDS,
        metavar="SECONDS",
        help=f"Seconds between sampled frames (default {DEFAULT_SAMPLE_INTERVAL_SECONDS})",
    )
    parser.add_argument(
        "--max-pixel-shift",
        type=int,
        default=DEFAULT_MAX_PIXEL_SHIFT,
        metavar="PIXELS",
        help=(
            "Compare each reference shifted by every vertical/horizontal "
            "offset from -PIXELS through +PIXELS "
            f"(default {DEFAULT_MAX_PIXEL_SHIFT})"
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
        type=parse_duration,
        default=0.0,
        metavar="DURATION",
        help=(
            "Start searching at this stream timestamp "
            "(seconds, MM:SS, or HH:MM:SS; default 0)"
        ),
    )
    parser.add_argument(
        "--stop-at",
        type=parse_duration,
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
    args = parser.parse_args(argv)

    if not args.video.is_file():
        parser.error(f"File not found: {args.video}")
    cuts_file = args.cuts_file or default_cuts_file_path(args.video)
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

    with cuts_file.open("w", encoding="utf-8") as cuts_output:
        matches = find_reference_matches(
            args.video,
            references,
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
            on_match=lambda match: write_cut_point(cuts_output, match),
        )
    print(f"Cut points written to: {cuts_file}")
    if not matches:
        print("No matching frames found.")
        return 0

    for index, match in enumerate(matches, start=1):
        print(
            f"{index}. {format_hms(match.timestamp_s)} "
            f"(length {format_clock(match_interval_seconds(matches[:index - 1], match.timestamp_s))}) "
            f"({match.timestamp_s:.3f}s)  "
            f"MSE={match.distance:.2f}  reference={match.reference}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
