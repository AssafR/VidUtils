"""Find repeated reference-image matches in a video and report their timestamps.

This is a timestamp-only helper; it does not cut or write video files.

Example:
    uv run locate-breaks input.mkv --reference logo.png --skip-ahead 25:30
    uv run locate-breaks input.mkv --reference "reference images/logo*.png" --skip-ahead 25:30

Use double quotes around wildcard patterns in Windows CMD. CMD passes the
pattern as one argument, and this script expands it to matching files.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence, TextIO

import cv2
import numpy as np

from vidutils.trimming.save_frame_from_file import _load_reference_bgr
from vidutils.core.time_utils import format_hms, parse_duration
from vidutils.core.utils import (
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
MIN_LUMINANCE_CORRELATION = 0.85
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


@contextmanager
def lock_reference_stats(path: Path):
    # Keep this file in place so every process locks the same file even when
    # the JSON file is atomically replaced.
    with path.with_name(path.name + ".lock").open("a+b") as lock:
        if os.name == "nt":
            import errno
            import msvcrt

            while True:
                try:
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno != errno.EACCES:
                        raise
                    time.sleep(0.05)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def read_reference_stats(path: Path) -> dict[str, int]:
    try:
        with path.open(encoding="utf-8") as source:
            counts = json.load(source)
    except FileNotFoundError:
        return {}
    if not isinstance(counts, dict) or any(
        type(count) is not int or count < 0 for count in counts.values()
    ):
        raise ValueError(f"Invalid reference usage counts in {path}")
    return counts


def update_reference_stats(
    path: Path, *, increment: str | None = None,
    merges: Sequence[tuple[str, str]] = (),
) -> dict[str, int]:
    with lock_reference_stats(path):
        counts = read_reference_stats(path)
        changed = increment is not None
        if increment is not None:
            counts[increment] = counts.get(increment, 0) + 1
        for duplicate, retained in merges:
            if duplicate != retained and duplicate in counts:
                counts[retained] = counts.get(retained, 0) + counts.pop(duplicate)
                changed = True
        if not changed:
            return counts
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as output:
            temp_path = Path(output.name)
            try:
                json.dump(counts, output, indent=2)
                output.write("\n")
                output.close()
                temp_path.replace(path)
            finally:
                output.close()
                temp_path.unlink(missing_ok=True)
        return counts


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


@dataclass(frozen=True)
class FrameLuminanceStats:
    mean: np.floating
    std: np.floating
    centered: np.ndarray

    @classmethod
    def from_box(cls, box: np.ndarray) -> FrameLuminanceStats:
        mean = box.mean()
        return cls(mean, box.std(), box - mean)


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

    def minimum_mse(
        self, frame_box: np.ndarray, normalize_luminance: bool, *,
        frame_stats: FrameLuminanceStats | None = None,
    ) -> float:
        if not normalize_luminance:
            return float(((self.boxes - frame_box) ** 2).mean(axis=(1, 2)).min())

        if frame_stats is None:
            frame_stats = FrameLuminanceStats.from_box(frame_box)
        if frame_stats.std <= 1e-6:
            return math.inf
        valid_variance = self.variances > 1e-6
        variance = np.where(valid_variance, self.variances, 1.0)
        covariance = (self.centered * frame_stats.centered).mean(
            axis=(1, 2), keepdims=True
        )
        valid = valid_variance & (
            covariance / (frame_stats.std * np.sqrt(variance)) >= MIN_LUMINANCE_CORRELATION
        )
        if not valid.any():
            return math.inf
        mask = valid[:, 0, 0]
        gain = np.clip(covariance[mask] / variance[mask], 0.7, 1.3)
        offset = np.clip(frame_stats.mean - gain * self.means[mask], -20.0, 20.0)
        differences = gain * self.boxes[mask] + offset - frame_box
        return float((differences ** 2).mean(axis=(1, 2)).min())


@dataclass(frozen=True)
class ReferenceCorrelationBatch:
    indices: tuple[int, ...]
    centered: np.ndarray
    std: np.ndarray
    valid_variance: np.ndarray

    @classmethod
    def from_references(
        cls, indices: Sequence[int],
        reference_images: Sequence[tuple[Path, PreparedReference]],
    ) -> ReferenceCorrelationBatch:
        prepared = [reference_images[index][1] for index in indices]
        variances = np.stack([ref.variances.ravel() for ref in prepared])
        return cls(
            tuple(indices),
            np.stack([ref.centered.reshape(len(ref.boxes), -1) for ref in prepared]),
            np.sqrt(variances),
            variances > 1e-6,
        )

    def candidates(self, stats: FrameLuminanceStats) -> list[int]:
        if stats.std <= 1e-6:
            return []
        # Leave room for float32 accumulation differences. The scalar scorer
        # makes the final decision, including for shifts near the cutoff.
        cutoff = MIN_LUMINANCE_CORRELATION - 0.001
        pixels = stats.centered.ravel()
        covariance = np.einsum("rsp,p->rs", self.centered, pixels) / pixels.size
        possible = self.valid_variance & (covariance >= cutoff * stats.std * self.std)
        return [self.indices[i] for i in np.flatnonzero(possible.any(axis=1))]


def comparison_band_mask(ignore_y_band: tuple[float, float], max_pixel_shift: int) -> np.ndarray:
    """Keep comparison pixels outside an ignored full-frame horizontal band.

    The existing comparison box covers the central 50% of the source frame.
    Expand the ignored rows by the allowed shift so variable content cannot
    re-enter the comparison when a reference is shifted.
    """
    y0, y1 = ignore_y_band
    if not 0 <= y0 < y1 <= 1:
        raise ValueError("The ignored band must have ordered normalized y coordinates")
    width, height = RESIZE_DIM_FOR_MSE
    source_y = .25 + (np.arange(height) + .5) / (2 * height)
    margin = max_pixel_shift / (2 * height)
    keep = (source_y < y0 - margin) | (source_y > y1 + margin)
    if not keep.any():
        raise ValueError("The ignored band leaves no pixels in the comparison box")
    return np.broadcast_to(keep[:, None], (height, width)).copy()


def prepare_reference(path: Path, max_pixel_shift: int, comparison_mask: np.ndarray | None = None) -> PreparedReference:
    box = prepare_mse_comparison_box(_load_reference_bgr(path))
    shifts = range(-max_pixel_shift, max_pixel_shift + 1)
    boxes = np.stack([
        np.roll(box, shift=(row, col), axis=(0, 1))
        for row in shifts for col in shifts
    ])
    if comparison_mask is not None:
        boxes = boxes[:, comparison_mask][:, None, :]
    return PreparedReference.from_boxes(boxes)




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
    min_tail_s: float | None = MIN_FINAL_BLOCK_SECONDS,
    on_match: Callable[[ReferenceMatch], None] | None = None,
    reference_order: str = "exact",
    hot_accept_threshold: float | None = None,
    reference_stats: Path | None = None,
    distance_method: Callable[[np.ndarray, np.ndarray], float] = (
        calculate_mse_between_frames
    ),
    ignore_y_band: tuple[float, float] | None = None,
) -> list[ReferenceMatch]:
    """Keep the last sampled match in each fixed window opened by a first hit.

    Frames are compared with the existing center-cropped grayscale MSE metric.
    A frame matches if its distance to any reference is at or below the
    threshold. Timestamps are relative to the video stream. Once a window
    closes, call ``on_match`` with its selected hit and skip ahead from that hit.
    Omit cuts that would leave less than `min_tail_s` before a known EOF.
    Pass None to report matches without the final-block constraint.
    Optional ignore_y_band excludes normalized full-frame rows from both the
    reference and candidate comparison, without modifying either image.
    """
    if not references:
        raise ValueError("at least one reference image is required")
    if not math.isfinite(skip_ahead_s) or skip_ahead_s <= 0:
        raise ValueError("skip_ahead_s must be greater than zero")
    if not math.isfinite(match_window_s) or match_window_s < 0:
        raise ValueError("match_window_s must be finite and non-negative")
    if not math.isfinite(mse_threshold) or mse_threshold < 0:
        raise ValueError("mse_threshold must be non-negative")
    if reference_order not in ("exact", "adaptive"):
        raise ValueError("reference_order must be exact or adaptive")
    if hot_accept_threshold is not None and (
        reference_order != "adaptive" or not 0 <= hot_accept_threshold <= mse_threshold
    ):
        raise ValueError("hot_accept_threshold requires adaptive order and must be between zero and the MSE threshold")
    if hot_accept_threshold is None:
        hot_accept_threshold = mse_threshold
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
    if min_tail_s is not None and (not math.isfinite(min_tail_s) or min_tail_s < 0):
        raise ValueError("min_tail_s must be finite and non-negative, or None")

    use_prepared_comparison = distance_method is calculate_mse_between_frames
    comparison_mask = None
    if ignore_y_band is not None:
        if not use_prepared_comparison:
            raise ValueError("An ignored band requires the prepared MSE comparison")
        comparison_mask = comparison_band_mask(ignore_y_band, max_pixel_shift)
    if use_prepared_comparison:
        reference_images = [
            (reference, prepare_reference(reference, max_pixel_shift, comparison_mask)
             if comparison_mask is not None else prepare_reference(reference, max_pixel_shift))
            for reference in references
        ]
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
        keys = (
            {reference: str(reference.resolve()) for reference in references}
            if reference_stats is not None else {}
        )
        hot_indices: list[int] = []
        cold_indices = list(range(len(reference_images)))
        counts = {}
        if reference_stats is not None and reference_order == "adaptive":
            counts = update_reference_stats(reference_stats)
        if reference_order == "adaptive":
            ranked = sorted(cold_indices, key=lambda i: -counts.get(keys.get(references[i]), 0))
            hot_indices = ranked[:math.ceil(len(ranked) / 3)]
            hot_set = set(hot_indices)
            cold_indices = [i for i in cold_indices if i not in hot_set]

        def build_batch(indices: list[int]) -> ReferenceCorrelationBatch | None:
            if use_prepared_comparison and bounded_normalize_luminance and len(indices) > 1:
                return ReferenceCorrelationBatch.from_references(indices, reference_images)
            return None

        hot_batch, cold_batch = build_batch(hot_indices), build_batch(cold_indices)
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
            def record_match(match: ReferenceMatch, reference_index: int) -> None:
                nonlocal hot_batch, cold_batch
                cut_s = round(match.timestamp_s * 1000) / 1000
                if (min_tail_s is not None and end_of_file_s is not None
                        and cut_s > end_of_file_s - min_tail_s):
                    return
                matches.append(match)
                if reference_stats is not None:
                    update_reference_stats(reference_stats, increment=keys[match.reference])
                if reference_order == "adaptive":
                    if reference_index in hot_indices:
                        hot_indices.remove(reference_index)
                        hot_indices.insert(0, reference_index)
                    else:
                        cold_indices.remove(reference_index)
                        hot_indices.insert(0, reference_index)
                        hot_batch, cold_batch = build_batch(hot_indices), build_batch(cold_indices)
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
            pending_index = 0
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
                    record_match(selected, pending_index)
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
                    if comparison_mask is not None:
                        frame_box = frame_box[comparison_mask][None, :]
                    frame_stats = (
                        FrameLuminanceStats.from_box(frame_box)
                        if bounded_normalize_luminance else None
                    )
                else:
                    image = frame.to_ndarray(format="bgr24")
                best_match: tuple[float, int] | None = None
                for indices, batch in ((hot_indices, hot_batch), (cold_indices, cold_batch)):
                    if batch is not None and frame_stats is not None:
                        indices = batch.candidates(frame_stats)
                    for index in indices:
                        _, reference_image = reference_images[index]
                        if use_prepared_comparison:
                            distance = reference_image.minimum_mse(
                                frame_box, bounded_normalize_luminance,
                                frame_stats=frame_stats,
                            )
                        else:
                            distance = float(distance_method(image, reference_image))
                        candidate = (distance, index)
                        if distance <= mse_threshold and (
                            best_match is None or candidate < best_match
                        ):
                            best_match = candidate
                    if best_match is not None and best_match[0] <= hot_accept_threshold:
                        break

                next_sample_s = timestamp_s + sample_interval_s
                if best_match is None:
                    continue

                distance, reference_index = best_match
                match = ReferenceMatch(timestamp_s, references[reference_index], distance)
                if match_window_s > 0:
                    if pending_match is None:
                        window_end_s = timestamp_s + match_window_s
                    pending_match = match
                    pending_index = reference_index
                    continue
                record_match(match, reference_index)
                if max_matches is not None and len(matches) >= max_matches:
                    completed_scan = False
                    break
                next_search_s = timestamp_s + skip_ahead_s
                next_sample_s = max(next_sample_s, next_search_s)
                seek_to_s = next_search_s

            if pending_match is not None:
                record_match(pending_match, pending_index)
            if duration_s is not None:
                if completed_scan:
                    progress.update(max(0.0, duration_s - last_progress_s))
                # Keep the numeric total available for tqdm's final display.
                progress.total = duration_s

    return matches
