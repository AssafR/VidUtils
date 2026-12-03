"""Detect and trim uninformative padding at the beginning and end of a video.

Usage:
    uv run trim_padding.py input.mp4
    uv run trim_padding.py input.mp4 -o trimmed.mkv

Writes ``{input}_trimmed.mkv`` next to the input. Removed beginning and ending
areas are also saved as ``{input}_begin.mkv`` and ``{input}_end.mkv`` when
present. All video, audio, and subtitle streams are copied without
re-encoding (fast). Auxiliary data and attachment streams are excluded
to improve output-container compatibility.

Cuts are snapped OUTWARD to keyframes so informative content is preserved;
some removable padding may remain:
  * start: the last keyframe at or before the first informative frame;
  * end:   the first keyframe after the last informative frame.

Blue screens, black frames, and high-entropy static/noise can be classified as
removable. The beginning is scanned forward and the ending is searched with
random-access seeks, avoiding decoding the (usually long) middle of the file.
The trailing search assumes the removable padding is a single final run. An
explicit ``--ignore-last-seconds`` option can be used when a short burst of
content after that run should also be discarded.

Possible future option: "smart cut" (NOT implemented)
-----------------------------------------------------
Get an exact start frame while still copying almost everything:
  1. Find K, the first keyframe at or after the desired start frame.
  2. Re-encode only [start frame, K) -- at most one GOP -- with x264 settings
     mirroring the source (codec, profile, level, resolution, pix_fmt, frame
     rate, timebase) so the pieces are splice-compatible.
  3. Stream-copy [K, end of kept range) for video, and cut the other streams
     with ``-c copy``.
  4. Join both pieces with the concat demuxer (``-c copy``).
Caveats: the re-encoded head must match the source stream exactly or the seam
glitches; open GOPs / B-frames right after K may reference frames before K,
so cut at a closed-GOP keyframe or re-encode slightly further; if the start
already is a keyframe, no re-encode is needed. The end is already handled by
the outward keyframe snapping above, so only the start would need this.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

DEFAULT_BLUE_THRESHOLD = 0.1
DEFAULT_NOISE_ENTROPY_THRESHOLD = 4.5
DEFAULT_BLACK_ENTROPY_THRESHOLD = 1.9
DEFAULT_BLACK_BRIGHTNESS_THRESHOLD = 5.0
DEFAULT_DARK_NOISE_ENTROPY_THRESHOLD = 4.0
DEFAULT_DARK_NOISE_MIN_ENTROPY_THRESHOLD = 2.8
DEFAULT_DARK_NOISE_BRIGHTNESS_THRESHOLD = 40.0
DEFAULT_DARK_NOISE_CONTRAST_THRESHOLD = 15.0
DEFAULT_MIN_REMOVABLE_STREAK_SECONDS = 10.0
MIN_REMOVABLE_WINDOW_FRACTION = 0.9
REMOVABLE_WINDOW_SAMPLE_INTERVAL_SECONDS = 0.5
LEADING_BLUE_CONFIRMATION_SECONDS = 1.0


def is_black_frame(
    frame_bgr: np.ndarray,
    entropy: float,
    black_entropy_threshold: float,
    black_brightness_threshold: float,
) -> bool:
    return (
        entropy <= black_entropy_threshold
        and float(np.mean(frame_bgr)) <= black_brightness_threshold
    )


def is_dark_noisy_frame(
    frame_bgr: np.ndarray,
    entropy: float,
    dark_noise_min_entropy_threshold: float,
    dark_noise_entropy_threshold: float,
    dark_noise_brightness_threshold: float,
    dark_noise_contrast_threshold: float = DEFAULT_DARK_NOISE_CONTRAST_THRESHOLD,
) -> bool:
    """Return whether a dim, textured frame is likely dark recording noise."""
    grayscale = np.mean(frame_bgr, axis=2)
    return (
        dark_noise_min_entropy_threshold <= entropy <= dark_noise_entropy_threshold
        and float(np.mean(frame_bgr)) <= dark_noise_brightness_threshold
        and float(np.std(grayscale)) <= dark_noise_contrast_threshold
    )


def calculate_removable_signal_distance(
    frame_bgr: np.ndarray,
    _reference_bgr: np.ndarray | None = None,
    noise_entropy_threshold: float = DEFAULT_NOISE_ENTROPY_THRESHOLD,
    black_entropy_threshold: float = DEFAULT_BLACK_ENTROPY_THRESHOLD,
    black_brightness_threshold: float = DEFAULT_BLACK_BRIGHTNESS_THRESHOLD,
    dark_noise_entropy_threshold: float = DEFAULT_DARK_NOISE_ENTROPY_THRESHOLD,
    dark_noise_min_entropy_threshold: float = DEFAULT_DARK_NOISE_MIN_ENTROPY_THRESHOLD,
    dark_noise_brightness_threshold: float = DEFAULT_DARK_NOISE_BRIGHTNESS_THRESHOLD,
    dark_noise_contrast_threshold: float = DEFAULT_DARK_NOISE_CONTRAST_THRESHOLD,
) -> float:
    """Return blue distance, treating static, black, and dark-noise frames as removable."""
    from save_frame_from_file import calculate_blue_screen_distance, calculate_local_entropy

    entropy = calculate_local_entropy(frame_bgr)
    if entropy >= noise_entropy_threshold or is_black_frame(
        frame_bgr,
        entropy,
        black_entropy_threshold,
        black_brightness_threshold,
    ) or is_dark_noisy_frame(
        frame_bgr,
        entropy,
        dark_noise_entropy_threshold=dark_noise_entropy_threshold,
        dark_noise_brightness_threshold=dark_noise_brightness_threshold,
        dark_noise_min_entropy_threshold=dark_noise_min_entropy_threshold,
        dark_noise_contrast_threshold=dark_noise_contrast_threshold,
    ):
        return 0.0
    return calculate_blue_screen_distance(frame_bgr)


def classify_signal_types(
    frame_bgr: np.ndarray,
    blue_threshold: float,
    noise_entropy_threshold: float,
    black_entropy_threshold: float,
    black_brightness_threshold: float = DEFAULT_BLACK_BRIGHTNESS_THRESHOLD,
    dark_noise_entropy_threshold: float = DEFAULT_DARK_NOISE_ENTROPY_THRESHOLD,
    dark_noise_min_entropy_threshold: float = DEFAULT_DARK_NOISE_MIN_ENTROPY_THRESHOLD,
    dark_noise_brightness_threshold: float = DEFAULT_DARK_NOISE_BRIGHTNESS_THRESHOLD,
    dark_noise_contrast_threshold: float = DEFAULT_DARK_NOISE_CONTRAST_THRESHOLD,
) -> set[str]:
    from save_frame_from_file import calculate_blue_screen_distance, calculate_local_entropy

    kinds = set()
    is_blue = calculate_blue_screen_distance(frame_bgr) <= blue_threshold
    entropy = calculate_local_entropy(frame_bgr)
    if is_blue:
        kinds.add("BLUE")
    elif is_black_frame(
        frame_bgr,
        entropy,
        black_entropy_threshold,
        black_brightness_threshold,
    ):
        kinds.add("BLACK")
    if is_dark_noisy_frame(
        frame_bgr,
        entropy,
        dark_noise_min_entropy_threshold,
        dark_noise_entropy_threshold,
        dark_noise_brightness_threshold,
        dark_noise_contrast_threshold,
    ):
        kinds.add("DARK_NOISE")
    if entropy >= noise_entropy_threshold:
        kinds.add("STATIC")
    return kinds


def calculate_removable_window_distance(
    video: Path,
    start_s: float,
    end_s: float,
    blue_threshold: float,
    noise_entropy_threshold: float,
    black_entropy_threshold: float,
    *,
    blue_only: bool = False,
    black_brightness_threshold: float = DEFAULT_BLACK_BRIGHTNESS_THRESHOLD,
    dark_noise_entropy_threshold: float = DEFAULT_DARK_NOISE_ENTROPY_THRESHOLD,
    dark_noise_min_entropy_threshold: float = DEFAULT_DARK_NOISE_MIN_ENTROPY_THRESHOLD,
    dark_noise_contrast_threshold: float = DEFAULT_DARK_NOISE_CONTRAST_THRESHOLD,
    dark_noise_brightness_threshold: float = DEFAULT_DARK_NOISE_BRIGHTNESS_THRESHOLD,
) -> float:
    """Return the non-removable fraction in a stream-relative time window."""
    if end_s <= start_s:
        return 1.0

    import av
    if blue_only:
        from save_frame_from_file import calculate_blue_screen_distance

    total_samples = 0
    removable_samples = 0
    first_frame_time = None
    last_frame_time = None
    next_sample_time = start_s
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        time_base = float(stream.time_base)
        origin = (stream.start_time or 0) * time_base
        frame_rate = float(stream.average_rate)
        sample_interval = max(
            REMOVABLE_WINDOW_SAMPLE_INTERVAL_SECONDS, 1.0 / frame_rate
        )
        frame_tolerance = max(1.5 / frame_rate, sample_interval)
        if start_s > 0.0:
            # MPEG-TS seeks can land on the next keyframe even with
            # ``backward=True``. Seek one sampling interval early so the
            # decoded window still covers its requested start.
            target_pts = round(
                (max(0.0, start_s - sample_interval) + origin) / time_base
            )
            container.seek(target_pts, backward=True, any_frame=False, stream=stream)
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            frame_time = frame.pts * time_base - origin
            if frame_time < start_s:
                continue
            if frame_time >= end_s:
                break
            if first_frame_time is None:
                first_frame_time = frame_time
            last_frame_time = frame_time
            if frame_time >= next_sample_time:
                image = frame.to_ndarray(format="bgr24")
                if blue_only:
                    distance = calculate_blue_screen_distance(image)
                else:
                    distance = calculate_removable_signal_distance(
                        image,
                        noise_entropy_threshold=noise_entropy_threshold,
                        black_entropy_threshold=black_entropy_threshold,
                        black_brightness_threshold=black_brightness_threshold,
                        dark_noise_entropy_threshold=dark_noise_entropy_threshold,
                        dark_noise_min_entropy_threshold=dark_noise_min_entropy_threshold,
                        dark_noise_brightness_threshold=dark_noise_brightness_threshold,
                        dark_noise_contrast_threshold=dark_noise_contrast_threshold,
                    )
                total_samples += 1
                if distance <= blue_threshold:
                    removable_samples += 1
                while next_sample_time <= frame_time:
                    next_sample_time += sample_interval

    expected_samples = int(
        np.ceil((end_s - start_s) / sample_interval)
    )
    if (
        total_samples == 0
        or total_samples < expected_samples * 0.8
        or first_frame_time is None
        or last_frame_time is None
        or first_frame_time > start_s + frame_tolerance
        or last_frame_time < end_s - frame_tolerance
    ):
        return 1.0
    return 1.0 - removable_samples / total_samples


def is_confirmed_removable_window(nonremovable_fraction: float) -> bool:
    return is_confirmed_window(nonremovable_fraction, removable=True)


def is_confirmed_informative_window(nonremovable_fraction: float) -> bool:
    return is_confirmed_window(nonremovable_fraction, removable=False)


def is_confirmed_window(
    nonremovable_fraction: float, *, removable: bool
) -> bool:
    matching_fraction = (
        1.0 - nonremovable_fraction if removable else nonremovable_fraction
    )
    return matching_fraction >= MIN_REMOVABLE_WINDOW_FRACTION


def find_first_sustained_informative_frame(
    video_file: Path,
    threshold: float,
    noise_entropy_threshold: float,
    black_entropy_threshold: float,
    minimum_streak_seconds: float,
    black_brightness_threshold: float,
    duration_seconds: float,
    dark_noise_entropy_threshold: float = DEFAULT_DARK_NOISE_ENTROPY_THRESHOLD,
    dark_noise_brightness_threshold: float = DEFAULT_DARK_NOISE_BRIGHTNESS_THRESHOLD,
    dark_noise_min_entropy_threshold: float = DEFAULT_DARK_NOISE_MIN_ENTROPY_THRESHOLD,
    dark_noise_contrast_threshold: float = DEFAULT_DARK_NOISE_CONTRAST_THRESHOLD,
) -> tuple[int, float] | None:
    import av
    from utils import EtaTqdm

    with av.open(str(video_file)) as container:
        stream = container.streams.video[0]
        time_base = float(stream.time_base)
        origin = (stream.start_time or 0) * time_base
        with EtaTqdm(
            desc="* Scanning for sustained leading content",
            unit=" frames",
        ) as progress:
            for frame_no, frame in enumerate(container.decode(stream)):
                progress.update(1)
                if frame.pts is None:
                    continue
                frame_time = frame.pts * time_base
                relative_time = frame_time - origin
                progress.set_postfix(t=f"{relative_time:.1f}s", refresh=False)
                if relative_time + minimum_streak_seconds > duration_seconds:
                    break
                frame_bgr = frame.to_ndarray(format="bgr24")
                frame_distance = calculate_removable_signal_distance(
                    frame_bgr,
                    noise_entropy_threshold=noise_entropy_threshold,
                    black_entropy_threshold=black_entropy_threshold,
                    black_brightness_threshold=black_brightness_threshold,
                    dark_noise_entropy_threshold=dark_noise_entropy_threshold,
                    dark_noise_min_entropy_threshold=dark_noise_min_entropy_threshold,
                    dark_noise_brightness_threshold=dark_noise_brightness_threshold,
                    dark_noise_contrast_threshold=dark_noise_contrast_threshold,
                )
                if frame_distance <= threshold:
                    continue
                window_distance = calculate_removable_window_distance(
                    video_file,
                    relative_time,
                    relative_time + minimum_streak_seconds,
                    threshold,
                    noise_entropy_threshold,
                    black_entropy_threshold,
                    black_brightness_threshold=black_brightness_threshold,
                    dark_noise_entropy_threshold=dark_noise_entropy_threshold,
                    dark_noise_min_entropy_threshold=dark_noise_min_entropy_threshold,
                    dark_noise_brightness_threshold=dark_noise_brightness_threshold,
                    dark_noise_contrast_threshold=dark_noise_contrast_threshold,
                )
                if is_confirmed_informative_window(window_distance):
                    return frame_no, frame_time
    return None


def find_content_range(
    video_file: Path,
    threshold: float,
    noise_entropy_threshold: float = DEFAULT_NOISE_ENTROPY_THRESHOLD,
    black_entropy_threshold: float = DEFAULT_BLACK_ENTROPY_THRESHOLD,
    minimum_streak_seconds: float = DEFAULT_MIN_REMOVABLE_STREAK_SECONDS,
    black_brightness_threshold: float = DEFAULT_BLACK_BRIGHTNESS_THRESHOLD,
    ignored_trailing_seconds: float = 0.0,
    dark_noise_entropy_threshold: float = DEFAULT_DARK_NOISE_ENTROPY_THRESHOLD,
    dark_noise_brightness_threshold: float = DEFAULT_DARK_NOISE_BRIGHTNESS_THRESHOLD,
    dark_noise_min_entropy_threshold: float = DEFAULT_DARK_NOISE_MIN_ENTROPY_THRESHOLD,
    dark_noise_contrast_threshold: float = DEFAULT_DARK_NOISE_CONTRAST_THRESHOLD,
) -> tuple[int, float, float]:
    """Return the leading content frame/time and conservative trailing boundary.

    Times are the frames' real presentation times relative to the start of the
    video stream, so no constant frame rate is assumed anywhere. With a
    nonzero minimum streak, each trailing probe is validated against a
    qualifying look-forward window. When ``ignored_trailing_seconds`` is
    positive, the trailing search ends that many seconds before the file end;
    content in the ignored interval is discarded with the trailing padding.
    """
    import av
    from PIL import Image
    from utils import EtaTqdm

    from save_frame_from_file import find_first_dissimilar_frame, find_last_dissimilar_frame_time

    with av.open(str(video_file)) as container:
        stream = container.streams.video[0]
        time_base = float(stream.time_base)
        origin = (stream.start_time or 0) * time_base
        duration_s = float(container.duration) / av.time_base
        window_sample_interval = max(
            REMOVABLE_WINDOW_SAMPLE_INTERVAL_SECONDS,
            1.0 / float(stream.average_rate),
        )
    if ignored_trailing_seconds < 0.0:
        raise ValueError("ignored_trailing_seconds must be non-negative")
    if ignored_trailing_seconds >= duration_s:
        raise ValueError("ignored_trailing_seconds must be shorter than the video")
    search_end_s = duration_s - ignored_trailing_seconds

    reference = Image.new("RGB", (1, 1), color="black")  # unused by the blue distance

    def distance_method(frame_bgr: np.ndarray, reference_bgr: np.ndarray) -> float:
        return calculate_removable_signal_distance(
            frame_bgr,
            reference_bgr,
            noise_entropy_threshold,
            black_entropy_threshold,
            black_brightness_threshold=black_brightness_threshold,
            dark_noise_entropy_threshold=dark_noise_entropy_threshold,
            dark_noise_min_entropy_threshold=dark_noise_min_entropy_threshold,
            dark_noise_brightness_threshold=dark_noise_brightness_threshold,
            dark_noise_contrast_threshold=dark_noise_contrast_threshold,
        )

    first_no, _, first_time = find_first_dissimilar_frame(
        video_file,
        reference,
        min_frame=-1,
        with_time=True,
        mse_threshold=threshold,
        distance_method=distance_method,
    )
    if first_no is None or first_time is None:
        raise SystemExit("No content frame found; the video appears entirely blue or static.")

    search_first_time = first_time
    if (
        minimum_streak_seconds > 0.0
        and duration_s >= minimum_streak_seconds
    ):
        leading_window_distance = calculate_removable_window_distance(
            video_file,
            0.0,
            minimum_streak_seconds,
            threshold,
            noise_entropy_threshold,
            black_entropy_threshold,
            black_brightness_threshold=black_brightness_threshold,
            dark_noise_brightness_threshold=-1.0,
        )
        if is_confirmed_removable_window(leading_window_distance):
            leading_content = find_first_sustained_informative_frame(
                video_file,
                threshold,
                noise_entropy_threshold,
                black_entropy_threshold,
                minimum_streak_seconds,
                black_brightness_threshold,
                duration_s,
                dark_noise_entropy_threshold,
                -1.0,
                dark_noise_min_entropy_threshold,
                -1.0,
            )
            if leading_content is not None:
                first_no, first_time = leading_content
                search_first_time = first_time
            else:
                first_no = 0
                first_time = origin

    with EtaTqdm(desc="* Bisection search for trailing removable streak", unit=" probes") as bar:
        def on_probe(time_s: float, distance: float) -> None:
            bar.update(1)
            bar.set_postfix(t=f"{time_s:.3f}s", distance=f"{distance:.3f}")

        def sustained_signal_distance(time_s: float, frame_bgr: np.ndarray) -> float:
            frame_distance = calculate_removable_signal_distance(
                frame_bgr,
                noise_entropy_threshold=noise_entropy_threshold,
                black_entropy_threshold=black_entropy_threshold,
                black_brightness_threshold=black_brightness_threshold,
                dark_noise_entropy_threshold=dark_noise_entropy_threshold,
                dark_noise_min_entropy_threshold=dark_noise_min_entropy_threshold,
                dark_noise_brightness_threshold=dark_noise_brightness_threshold,
                dark_noise_contrast_threshold=dark_noise_contrast_threshold,
            )
            if frame_distance > threshold:
                return 1.0
            if minimum_streak_seconds == 0.0:
                return frame_distance
            window_start = time_s - origin
            window_end = window_start + minimum_streak_seconds
            if window_end > duration_s + window_sample_interval:
                return 1.0
            # A seek can return a frame slightly after the requested time.
            # For that small overrun, check coverage only through EOF.
            window_end = min(window_end, duration_s)
            window_distance = calculate_removable_window_distance(
                video_file,
                window_start,
                window_end,
                threshold,
                noise_entropy_threshold,
                black_entropy_threshold,
                black_brightness_threshold=black_brightness_threshold,
                dark_noise_entropy_threshold=dark_noise_entropy_threshold,
                dark_noise_min_entropy_threshold=dark_noise_min_entropy_threshold,
                dark_noise_brightness_threshold=dark_noise_brightness_threshold,
            )
            if not is_confirmed_removable_window(window_distance):
                return 1.0
            return window_distance

        known_similar_time = None
        if ignored_trailing_seconds > 0.0:
            known_similar_time = origin + search_end_s
            if minimum_streak_seconds > 0.0:
                known_similar_time -= minimum_streak_seconds
        elif minimum_streak_seconds > 0.0:
            known_similar_time = origin + duration_s - minimum_streak_seconds
        if known_similar_time is not None and (
            minimum_streak_seconds > 0.0
            and known_similar_time <= search_first_time
        ):
            return first_no, first_time - origin, search_end_s

        last_time, _ = find_last_dissimilar_frame_time(
            video_file,
            reference,
            known_dissimilar_time=search_first_time,
            on_probe=on_probe,
            mse_threshold=(
                threshold
                if minimum_streak_seconds == 0.0
                else 1.0 - MIN_REMOVABLE_WINDOW_FRACTION
            ),
            distance_method=distance_method,
            distance_method_at_time=(
                None if minimum_streak_seconds == 0.0 else sustained_signal_distance
            ),
            known_similar_time=known_similar_time,
        )
    if last_time is None:
        if minimum_streak_seconds > 0.0:
            return first_no, first_time - origin, duration_s
        raise SystemExit("Could not locate the end of the content.")
    return first_no, first_time - origin, last_time - origin


def find_keyframe_bounds(
    video_file: Path, first_time: float, last_time: float
) -> tuple[float, float | None]:
    """Return (start_s, end_s) snapped outward to keyframes.

    start_s: time of the last keyframe at or before ``first_time``.
    end_s:   time of the first keyframe after ``last_time``, or None if there
             is none (keep until end of file).
    Times are relative to the start of the video stream.
    """
    import av
    from utils import snap_range_to_keyframes

    with av.open(str(video_file)) as container:
        stream = container.streams.video[0]
        time_base = float(stream.time_base)
        origin = (stream.start_time or 0) * time_base
        eps = 0.25 / float(stream.average_rate)
        keyframes: list[float] = []
        for target_index, target_s in enumerate(
            (max(0.0, first_time), last_time)
        ):
            container.seek(
                round((target_s + origin) / time_base),
                backward=True,
                any_frame=False,
                stream=stream,
            )
            for packet in container.demux(stream):
                if packet.pts is None or not packet.is_keyframe:
                    continue
                key_s = packet.pts * time_base - origin
                keyframes.append(key_s)
                if target_index == 0 or key_s > last_time + eps:
                    break
    return snap_range_to_keyframes(
        max(0.0, first_time),
        last_time,
        sorted(set(keyframes)),
        end_strict=True,
    )

def build_ffmpeg_command(
    video_file: Path,
    output_file: Path,
    seek_s: float,
    start_s: float,
    end_s: float | None,
    overwrite: bool,
) -> list[str]:
    # Stream-copy from the keyframe boundary so packets do not begin in the
    # middle of a GOP with DTS values that precede the first copied packet.
    # This may retain some removable frames before the first content frame,
    # which is preferable to producing non-monotonic timestamps.
    duration_args = [] if end_s is None else ["-t", f"{end_s - start_s:.6f}"]
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "warning", "-stats",
        "-y" if overwrite else "-n",
        "-ss", f"{start_s:.6f}",
        *duration_args,
        "-fflags", "+genpts",
        "-i", str(video_file),
        "-map", "0:v?",
        "-map", "0:a?",
        "-map", "0:s?",
        "-map_metadata", "0",
        "-map_chapters", "0",
        "-c", "copy",
        "-avoid_negative_ts", "make_zero",
        str(output_file),
    ]


def _run_ffmpeg(command: list[str]) -> int:
    print("\n\n", flush=True)
    try:
        return subprocess.run(command).returncode
    finally:
        print("\n\n", flush=True)


def build_inspection_clip_commands(
    video_file: Path,
    beginning_output: Path,
    ending_output: Path,
    beginning_end_s: float,
    end_s: float | None,
    duration_s: float,
    overwrite: bool,
) -> list[tuple[Path, list[str]]]:
    commands = []
    if beginning_end_s > 0.005:
        commands.append(
            (
                beginning_output,
                build_ffmpeg_command(
                    video_file,
                    beginning_output,
                    0.0,
                    0.0,
                    beginning_end_s,
                    overwrite,
                ),
            )
        )
    if end_s is not None and duration_s - end_s > 0.005:
        commands.append(
            (
                ending_output,
                build_ffmpeg_command(
                    video_file,
                    ending_output,
                    end_s,
                    end_s,
                    None,
                    overwrite,
                ),
            )
        )
    return commands


def video_pts_span(video_file: Path) -> tuple[float, float]:
    """(first, last) video presentation time in seconds, from packets only."""
    import av

    with av.open(str(video_file)) as container:
        stream = container.streams.video[0]
        times = [
            p.pts * float(stream.time_base)
            for p in container.demux(stream)
            if p.pts is not None
        ]
    return min(times), max(times)

def format_hms(seconds: float, precision: int = 2) -> str:
    units_per_second = 10**precision
    rounded_units = round(seconds * units_per_second)
    duration = timedelta(
        microseconds=abs(rounded_units) * (1_000_000 // units_per_second)
    )
    stamp = datetime(2000, 1, 1) + (duration - timedelta(days=duration.days))
    sign = "-" if rounded_units < 0 else ""
    hours = duration.days * 24 + stamp.hour
    fraction = stamp.strftime("%f")[:precision]
    return f"{sign}{hours:02d}:{stamp:%M:%S}.{fraction}"


def format_time_difference(start_s: float, end_s: float) -> str:
    """Return the difference between two timestamps as HH:MM:SS.sss."""
    return format_hms(end_s - start_s, precision=3)


def scan_signal_types(
    video: Path,
    start_s: float,
    end_s: float | None,
    blue_threshold: float,
    noise_entropy_threshold: float,
    black_entropy_threshold: float,
    description: str,
    black_brightness_threshold: float = DEFAULT_BLACK_BRIGHTNESS_THRESHOLD,
    dark_noise_entropy_threshold: float = DEFAULT_DARK_NOISE_ENTROPY_THRESHOLD,
    dark_noise_brightness_threshold: float = DEFAULT_DARK_NOISE_BRIGHTNESS_THRESHOLD,
    dark_noise_min_entropy_threshold: float = DEFAULT_DARK_NOISE_MIN_ENTROPY_THRESHOLD,
    dark_noise_contrast_threshold: float = DEFAULT_DARK_NOISE_CONTRAST_THRESHOLD,
) -> set[str]:
    """Classify every decoded video frame in a stream-relative interval."""
    import av
    from utils import EtaTqdm

    kinds: set[str] = set()
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        time_base = float(stream.time_base)
        origin = (stream.start_time or 0) * time_base
        if start_s > 0.0:
            target_pts = round((start_s + origin) / time_base)
            container.seek(target_pts, backward=True, any_frame=False, stream=stream)
        with EtaTqdm(desc=f"* {description}", unit=" frames") as progress:
            for frame in container.decode(stream):
                progress.update(1)
                if frame.pts is None:
                    continue
                frame_time = frame.pts * time_base - origin
                if frame_time < start_s:
                    continue
                if end_s is not None and frame_time >= end_s:
                    break
                kinds.update(
                    classify_signal_types(
                        frame.to_ndarray(format="bgr24"),
                        blue_threshold,
                        noise_entropy_threshold,
                        black_entropy_threshold,
                        black_brightness_threshold,
                        dark_noise_entropy_threshold,
                        dark_noise_min_entropy_threshold,
                        dark_noise_brightness_threshold,
                        dark_noise_contrast_threshold,
                    )
                )
    return kinds


def classify_removed_areas(
    video: Path,
    start_s: float,
    end_s: float | None,
    blue_threshold: float,
    noise_entropy_threshold: float,
    black_entropy_threshold: float = DEFAULT_BLACK_ENTROPY_THRESHOLD,
    black_brightness_threshold: float = DEFAULT_BLACK_BRIGHTNESS_THRESHOLD,
    dark_noise_entropy_threshold: float = DEFAULT_DARK_NOISE_ENTROPY_THRESHOLD,
    dark_noise_brightness_threshold: float = DEFAULT_DARK_NOISE_BRIGHTNESS_THRESHOLD,
    dark_noise_min_entropy_threshold: float = DEFAULT_DARK_NOISE_MIN_ENTROPY_THRESHOLD,
    dark_noise_contrast_threshold: float = DEFAULT_DARK_NOISE_CONTRAST_THRESHOLD,
) -> tuple[set[str], set[str]]:
    """Return the signal types present in the full leading and trailing cut areas."""
    import av

    with av.open(str(video)) as container:
        total = float(container.duration) / av.time_base

    beginning = (
        scan_signal_types(
            video, 0.0, start_s, blue_threshold, noise_entropy_threshold,
            black_entropy_threshold,
            "Classifying beginning interval",
            black_brightness_threshold,
            dark_noise_entropy_threshold,
            dark_noise_brightness_threshold,
            dark_noise_min_entropy_threshold,
            dark_noise_contrast_threshold,
        )
        if start_s > 0.005
        else set()
    )
    ending = (
        scan_signal_types(
            video, end_s, None, blue_threshold, noise_entropy_threshold,
            black_entropy_threshold,
            "Classifying ending interval",
            black_brightness_threshold,
            dark_noise_entropy_threshold,
            dark_noise_brightness_threshold,
            dark_noise_min_entropy_threshold,
            dark_noise_contrast_threshold,
        )
        if end_s is not None and total - end_s > 0.005
        else set()
    )
    return beginning, ending


def format_signal_types(kinds: set[str]) -> str:
    ordered = [
        kind for kind in ("BLUE", "BLACK", "DARK_NOISE", "STATIC") if kind in kinds
    ]
    if not ordered:
        return "unclassified"
    if len(ordered) == 1:
        return ordered[0]
    if len(ordered) == 2:
        return f"{ordered[0]} and {ordered[1]} (both)"
    return ", ".join(ordered[:-1]) + f", and {ordered[-1]}"


def describe_removed_areas(
    video: Path,
    start_s: float,
    end_s: float | None,
    beginning_types: set[str] | None,
    ending_types: set[str] | None,
) -> str:
    """Describe the keyframe-aligned leading/trailing intervals the cut drops."""
    import av

    areas = []
    if start_s > 0.005:
        label = (
            f"{format_signal_types(beginning_types)} at beginning"
            if beginning_types is not None
            else "beginning interval"
        )
        areas.append(
            f"{label} from {format_hms(0)} to {format_hms(start_s)}"
        )
    if end_s is not None:
        with av.open(str(video)) as container:
            total = float(container.duration) / av.time_base
        if total - end_s > 0.005:
            label = (
                f"{format_signal_types(ending_types)} at end"
                if ending_types is not None
                else "ending interval"
            )
            areas.append(
                f"{label} from {format_hms(end_s)} to {format_hms(total)}"
            )
    if not areas:
        return "No removable areas found."
    return "Found removable areas: " + "; ".join(areas)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("video", type=Path, help="Input video file")
    parser.add_argument(
        "-o", "--output", type=Path,
        help="Output file (default: {input}_trimmed.mkv next to the input)",
    )
    parser.add_argument(
        "--threshold", type=float, default=DEFAULT_BLUE_THRESHOLD,
        help="Fraction of non-blue pixels above which a frame counts as content "
        f"(default {DEFAULT_BLUE_THRESHOLD})",
    )
    parser.add_argument(
        "--noise-entropy-threshold",
        type=float,
        default=DEFAULT_NOISE_ENTROPY_THRESHOLD,
        help="Local-entropy cutoff for classifying a frame as static noise "
        f"(default {DEFAULT_NOISE_ENTROPY_THRESHOLD}; lower values are more sensitive)",
    )
    parser.add_argument(
        "--black-entropy-threshold",
        type=float,
        default=DEFAULT_BLACK_ENTROPY_THRESHOLD,
        help="Local-entropy cutoff for a BLACK candidate, also requiring low brightness "
        f"(default {DEFAULT_BLACK_ENTROPY_THRESHOLD})",
    )
    parser.add_argument(
        "--black-brightness-threshold",
        type=float,
        default=DEFAULT_BLACK_BRIGHTNESS_THRESHOLD,
        help="Maximum mean 8-bit BGR intensity for BLACK classification "
        f"(default {DEFAULT_BLACK_BRIGHTNESS_THRESHOLD})",
    )
    parser.add_argument(
        "--dark-noise-entropy-threshold",
        type=float,
        default=DEFAULT_DARK_NOISE_ENTROPY_THRESHOLD,
        help=(
            "Upper local-entropy cutoff for DARK_NOISE classification; "
            "the lower bound is --black-entropy-threshold "
            f"(default {DEFAULT_DARK_NOISE_ENTROPY_THRESHOLD})"
        ),
    )
    parser.add_argument(
        "--dark-noise-min-entropy-threshold",
        type=float,
        default=DEFAULT_DARK_NOISE_MIN_ENTROPY_THRESHOLD,
        help=(
            "Lower local-entropy cutoff for DARK_NOISE classification "
            f"(default {DEFAULT_DARK_NOISE_MIN_ENTROPY_THRESHOLD})"
        ),
    )
    parser.add_argument(
        "--dark-noise-brightness-threshold",
        type=float,
        default=DEFAULT_DARK_NOISE_BRIGHTNESS_THRESHOLD,
        help=(
            "Maximum mean 8-bit BGR intensity for DARK_NOISE classification "
            f"(default {DEFAULT_DARK_NOISE_BRIGHTNESS_THRESHOLD})"
        ),
    )
    parser.add_argument(
        "--dark-noise-contrast-threshold",
        type=float,
        default=DEFAULT_DARK_NOISE_CONTRAST_THRESHOLD,
        help=(
            "Maximum grayscale standard deviation for DARK_NOISE classification "
            f"(default {DEFAULT_DARK_NOISE_CONTRAST_THRESHOLD})"
        ),
    )
    parser.add_argument(
        "--min-removable-streak-seconds",
        "--min-black-streak-seconds",
        dest="min_removable_streak_seconds",
        type=float,
        default=DEFAULT_MIN_REMOVABLE_STREAK_SECONDS,
        help="Minimum edge streak duration; requires at least 90 percent matching "
        f"samples in windows of this duration (default "
        f"{DEFAULT_MIN_REMOVABLE_STREAK_SECONDS} seconds). The legacy "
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
    beginning_output = video.with_name(f"{video.stem}_begin.mkv")
    ending_output = video.with_name(f"{video.stem}_end.mkv")

    first_no, first_time, last_time = find_content_range(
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
    start_s, end_s = find_keyframe_bounds(video, first_time, last_time)
    import av

    with av.open(str(video)) as container:
        duration_s = float(container.duration) / av.time_base
    seek_s = first_time
    if args.min_removable_streak_seconds > 0.0:
        leading_edge_is_confirmed = False
        if first_time >= args.min_removable_streak_seconds:
            if duration_s >= args.min_removable_streak_seconds:
                leading_window_distance = calculate_removable_window_distance(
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
                leading_edge_is_confirmed = is_confirmed_removable_window(
                    leading_window_distance
                )
        elif first_time > 0.0:
            blue_confirmation_duration = min(
                first_time, LEADING_BLUE_CONFIRMATION_SECONDS
            )
            blue_window_distance = calculate_removable_window_distance(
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
            leading_edge_is_confirmed = is_confirmed_removable_window(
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
        beginning_types, ending_types = classify_removed_areas(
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

    report = describe_removed_areas(
        video, seek_s, end_s, beginning_types, ending_types
    )
    print(f"* {report}")
    print("\n", flush=True)

    command = build_ffmpeg_command(
        video, output, seek_s, start_s, end_s, args.overwrite
    )
    inspection_commands = build_inspection_clip_commands(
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
    for inspection_path, inspection_command in inspection_commands:
        print(f"** Inspection clip {inspection_path}:")
        print(f"** {subprocess.list2cmdline(inspection_command)}")
    if args.dry_run:
        return 0

    result = _run_ffmpeg(command)
    try:
        if result != 0:
            return result
        out_first, out_last = video_pts_span(output)
        # Output times are shifted to start near 0; the span must cover the content.
        if out_last - out_first < last_time - first_time - 1e-3:
            print(
                f"* ERROR: output video spans "
                f"{format_time_difference(out_first, out_last)}, shorter than "
                f"the content ({format_time_difference(first_time, last_time)}); "
                "cut is wrong.",
                file=sys.stderr,
            )
            return 1
        print(
            f"* Wrote {output} "
            f"(video spans {format_time_difference(out_first, out_last)})"
        )
        for inspection_path, inspection_command in inspection_commands:
            inspection_result = _run_ffmpeg(inspection_command)
            if inspection_result != 0:
                print(
                    f"** ERROR: failed to write inspection clip {inspection_path}",
                    file=sys.stderr,
                )
                return inspection_result
            print(f"** Wrote inspection clip {inspection_path}")
        return 0
    finally:
        print(f"* {report}")

if __name__ == "__main__":
    sys.exit(main())
