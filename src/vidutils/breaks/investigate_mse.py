"""Collect MSE samples around expected reference-image occurrences.

Example:
    uv run investigate-mse input.mkv ^
        --reference slate.png --expected 00:57:35 --window 30 ^
        --max-pixel-shift 3 --output mse-investigation.csv
    uv run investigate-mse input.mkv ^
        --reference slate.png --expected 00:57:35 --window 30 ^
        --report-best

The output CSV is appendable, so run this command for multiple videos and
references to build one accumulated calibration dataset.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from vidutils.core.time_utils import parse_duration
from vidutils.trimming.save_frame_from_file import _load_reference_bgr
from vidutils.core.utils import calculate_mse_between_frames

CSV_FIELDS = [
    "video_path",
    "video_name",
    "reference_path",
    "reference_name",
    "expected_s",
    "frame_s",
    "offset_s",
    "mse",
    "shifted_mse",
    "best_vertical_shift",
    "best_horizontal_shift",
    "max_pixel_shift",
    "window_s",
    "sample_interval_s",
]


def shifted_mse(
    frame_bgr: np.ndarray,
    reference_bgr: np.ndarray,
    max_pixel_shift: int,
) -> tuple[float, int, int]:
    """Return the best MSE and its non-negative reference-image offset."""
    if max_pixel_shift < 0:
        raise ValueError("max_pixel_shift must be non-negative")
    best: tuple[float, int, int] | None = None
    for vertical_shift in range(max_pixel_shift + 1):
        for horizontal_shift in range(max_pixel_shift + 1):
            distance = float(
                calculate_mse_between_frames(
                    frame_bgr,
                    np.roll(
                        reference_bgr,
                        shift=(vertical_shift, horizontal_shift),
                        axis=(0, 1),
                    ),
                )
            )
            candidate = (distance, vertical_shift, horizontal_shift)
            if best is None or candidate < best:
                best = candidate
    assert best is not None
    return best


def collect_samples(
    video: Path,
    references: list[Path],
    expected_times_s: list[float],
    *,
    window_s: float,
    sample_interval_s: float,
    max_pixel_shift: int,
) -> list[dict[str, object]]:
    """Collect one row per sampled frame and reference."""
    if window_s < 0 or not math.isfinite(window_s):
        raise ValueError("window_s must be finite and non-negative")
    if sample_interval_s <= 0 or not math.isfinite(sample_interval_s):
        raise ValueError("sample_interval_s must be finite and positive")
    if max_pixel_shift < 0:
        raise ValueError("max_pixel_shift must be non-negative")
    if len(references) != len(expected_times_s):
        raise ValueError("each reference must have one corresponding expected time")

    reference_images = [
        (reference, _load_reference_bgr(reference), expected_s)
        for reference, expected_s in zip(references, expected_times_s)
    ]
    start_s = max(0.0, min(expected_times_s) - window_s)
    end_s = max(expected_times_s) + window_s
    import av

    rows: list[dict[str, object]] = []
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        if stream.time_base is None:
            raise ValueError("video stream has no time base")
        time_base = float(stream.time_base)
        origin = (stream.start_time or 0) * time_base
        container.seek(
            round((start_s + origin) / time_base),
            backward=True,
            any_frame=False,
            stream=stream,
        )
        next_sample_s = start_s
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            frame_s = frame.pts * time_base - origin
            if frame_s > end_s:
                break
            if frame_s < next_sample_s:
                continue
            image = frame.to_ndarray(format="bgr24")
            for reference, reference_image, expected_s in reference_images:
                mse = float(calculate_mse_between_frames(image, reference_image))
                shifted, vertical_shift, horizontal_shift = shifted_mse(
                    image,
                    reference_image,
                    max_pixel_shift,
                )
                rows.append(
                    {
                        "video_path": str(video),
                        "video_name": video.name,
                        "reference_path": str(reference),
                        "reference_name": reference.name,
                        "expected_s": f"{expected_s:.3f}",
                        "frame_s": f"{frame_s:.3f}",
                        "offset_s": f"{frame_s - expected_s:.3f}",
                        "mse": f"{mse:.6f}",
                        "shifted_mse": f"{shifted:.6f}",
                        "best_vertical_shift": vertical_shift,
                        "best_horizontal_shift": horizontal_shift,
                        "max_pixel_shift": max_pixel_shift,
                        "window_s": f"{window_s:.3f}",
                        "sample_interval_s": f"{sample_interval_s:.3f}",
                    }
                )
            next_sample_s = frame_s + sample_interval_s
    return rows


def append_csv(output: Path, rows: list[dict[str, object]], overwrite: bool) -> None:
    """Append rows with a header, or replace the file when requested."""
    mode = "w" if overwrite else "a"
    needs_header = overwrite or not output.exists() or output.stat().st_size == 0
    with output.open(mode, newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        if needs_header:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)
            stream.flush()


def print_best_matches(rows: list[dict[str, object]]) -> None:
    """Print the lowest-MSE sampled frame for each reference image."""
    best_by_reference: dict[str, dict[str, object]] = {}
    for row in rows:
        reference_name = str(row["reference_name"])
        if (
            reference_name not in best_by_reference
            or float(row["mse"]) < float(best_by_reference[reference_name]["mse"])
        ):
            best_by_reference[reference_name] = row

    for reference_name, row in best_by_reference.items():
        print(
            f"{reference_name}: frame_s={row['frame_s']} "
            f"mse={row['mse']} shifted_mse={row['shifted_mse']} "
            f"expected_s={row['expected_s']}"
        )
