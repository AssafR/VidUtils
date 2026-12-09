"""Video decoding and repeatable sampling for crop analysis."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import random
from typing import TYPE_CHECKING

import cv2

if TYPE_CHECKING:
    from crop_area_detection import CropAnalysis


def stratified_frame_indices(total: int, count: int, seed: int = 0) -> list[int]:
    """Pick one zero-based frame index per equal-sized interval."""
    if not 1 <= count <= total:
        raise ValueError("Expected a sample count between 1 and the frame count")
    rng = random.Random(seed)
    return [rng.randrange(i * total // count, (i + 1) * total // count)
            for i in range(count)]


def analyze_crop_video(path: str | Path, *, sample_every: int = 5,
                       subtitle_margin: int = 3, sample_count: int | None = 100,
                       seed: int = 0) -> CropAnalysis:
    """Seek to one random frame per interval, or scan with sample_count=None.

    Sampled subtitle limits cover only the frames actually read. The full
    scan also applies when the frame count is unavailable or fits the budget.
    sample_every controls picture analysis in full-scan mode only.
    """
    from crop_area_detection import analyze_crop_frames

    if sample_count is not None and sample_count < 1:
        raise ValueError("Expected a positive sample count or None")
    capture = cv2.VideoCapture(str(path))

    def decoded():
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield frame

    def sampled_frames(total, count):
        for slot, index in enumerate(stratified_frame_indices(total, count, seed)):
            start, end = slot * total // count, (slot + 1) * total // count
            # Container frame counts can overstate the decodable tail.
            for candidate in dict.fromkeys((index, (start + end) // 2, start)):
                if capture.set(cv2.CAP_PROP_POS_FRAMES, candidate):
                    ok, frame = capture.read()
                    if ok:
                        yield frame
                        break

    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {path}")
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if sample_count is not None and total > sample_count:
            result = analyze_crop_frames(sampled_frames(total, sample_count),
                                         subtitle_margin=subtitle_margin)
            return replace(result, sampled=True)
        stride = 1 if sample_count is not None and 0 < total <= sample_count else sample_every
        return analyze_crop_frames(decoded(), sample_every=stride,
                                   subtitle_margin=subtitle_margin)
    finally:
        capture.release()
