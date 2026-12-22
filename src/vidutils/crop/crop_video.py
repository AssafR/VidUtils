"""Video decoding and repeatable sampling for crop analysis."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
import random
from typing import TYPE_CHECKING

import av
import cv2
import numpy as np

from vidutils.core.video_sampling import TRANSPORT_STREAM_SUFFIXES, nominal_frame_grid, read_indexed_window

if TYPE_CHECKING:
    from vidutils.crop.crop_area_detection import CropAnalysis

DEFAULT_CROP_END_TRIM = .125


@dataclass(frozen=True)
class SampledFrame:
    index: int
    image: np.ndarray

    @cached_property
    def gray(self) -> np.ndarray:
        from vidutils.crop.crop_edge_measurement import _gray

        return _gray(self.image)


@dataclass(frozen=True)
class FrameAnalysis:
    results: dict
    sampled: bool
    end_trim: float


def stratified_frame_indices(total: int, count: int, seed: int = 0) -> list[int]:
    """Pick one zero-based frame index per equal-sized interval."""
    if not 1 <= count <= total:
        raise ValueError("Expected a sample count between 1 and the frame count")
    rng = random.Random(seed)
    return [rng.randrange(i * total // count, (i + 1) * total // count)
            for i in range(count)]


def analyze_video_frames(path: str | Path, detectors, *, sample_count: int | None = 100,
                         seed: int = 0, end_trim: float = DEFAULT_CROP_END_TRIM,
                         progress=None) -> FrameAnalysis:
    """Seek to one random frame per interval, or scan with sample_count=None.

    Each named detector observes the same frame objects and then returns its
    result from finish(). The detectors do not own decoding or sampling.
    """
    if not detectors:
        raise ValueError("Expected at least one detector")
    if sample_count is not None and sample_count < 1:
        raise ValueError("Expected a positive sample count or None")
    if not 0 <= end_trim < .5:
        raise ValueError("Expected an end trim fraction from 0 up to, but below, 0.5")
    capture = container = None

    def decoded():
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield SampledFrame(index, frame)
            index += 1

    def sampled_frames(total, count, offset):
        stream = container.streams.video[0] if container is not None else None
        for slot, index in enumerate(stratified_frame_indices(total, count, seed)):
            start, end = slot * total // count, (slot + 1) * total // count
            # Container frame counts can overstate the decodable tail.
            for candidate in dict.fromkeys((index, (start + end) // 2, start)):
                if stream is not None:
                    frames = read_indexed_window(container, stream, offset + candidate, 1, fps)
                    if frames:
                        yield SampledFrame(offset + candidate, frames[0])
                        break
                    continue
                if capture.set(cv2.CAP_PROP_POS_FRAMES, offset + candidate):
                    ok, frame = capture.read()
                    if ok:
                        yield SampledFrame(offset + candidate, frame)
                        break

    try:
        fps, total = 0., 0
        if sample_count is not None and Path(path).suffix.lower() in TRANSPORT_STREAM_SUFFIXES:
            container = av.open(str(path))
            if container.streams.video:
                fps, total = nominal_frame_grid(container, container.streams.video[0])
            if not fps or total <= sample_count:
                container.close()
                container = None
        if container is None:
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                raise ValueError(f"Could not open video: {path}")
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        sampled = sample_count is not None and total > sample_count
        offset = 0
        if sampled:
            offset = int(total * end_trim)
            span = total - 2 * offset
            expected = min(sample_count, span)
            frames = sampled_frames(span, expected, offset)
        else:
            expected = total
            frames = decoded()
        count = 0
        for count, frame in enumerate(frames, start=1):
            for detector in detectors.values():
                detector.observe(frame)
            if progress is not None and expected > 0:
                progress(count, expected)
        if not count:
            raise ValueError("No video frames could be decoded")
        return FrameAnalysis({name: detector.finish() for name, detector in detectors.items()},
                             sampled, end_trim if offset else 0)
    finally:
        if container is not None:
            container.close()
        if capture is not None:
            capture.release()


def analyze_crop_video(path: str | Path, *, sample_every: int = 5,
                       subtitle_margin: int = 3, sample_count: int | None = 100,
                       seed: int = 0, end_trim: float = DEFAULT_CROP_END_TRIM,
                       progress=None) -> CropAnalysis:
    """Measure crop and logos together, with targeted checks for tiny marks."""
    from vidutils.crop.crop_area_detection import CropDetector, resolve_crop
    from vidutils.crop.logo_detection import LogoDetector

    result = analyze_video_frames(path, {
        "crop": CropDetector(subtitle_margin=subtitle_margin,
                             sample_every=sample_every if sample_count is None else 1),
        "logo": LogoDetector(sample_every=sample_every if sample_count is None else 1),
    }, sample_count=sample_count, seed=seed, end_trim=end_trim, progress=progress)
    checked = 0
    with ExitStack() as resources:
        capture = container = None

        def check_tiny_mark(index, box):
            nonlocal capture, container, checked
            if checked >= 8:
                return None
            checked += 1
            if capture is None and container is None:
                if Path(path).suffix.lower() in TRANSPORT_STREAM_SUFFIXES:
                    container = resources.enter_context(av.open(str(path)))
                else:
                    capture = cv2.VideoCapture(str(path))
                    resources.callback(capture.release)
            if container is not None:
                stream = container.streams.video[0]
                fps, _ = nominal_frame_grid(container, stream)
                if not fps:
                    return None
                start = max(0, index - 2)
                frames = read_indexed_window(container, stream, start, index + 3 - start, fps)
                return _tiny_mark_in_frames(frames, start, index, box)
            return _tiny_mark_persists(capture, index, box)

        crop = resolve_crop(result.results["crop"], logos=result.results["logo"],
                            check_tiny_mark=check_tiny_mark)
    return replace(crop, sampled=result.sampled, sample_end_trim=result.end_trim)


def _tiny_mark_persists(capture, index, box):
    """Return False only after observing absence in at least two nearby frames."""
    start = max(0, index - 2)
    if (not capture.isOpened() or not capture.set(cv2.CAP_PROP_POS_FRAMES, start)
            or abs(capture.get(cv2.CAP_PROP_POS_FRAMES) - start) > .5):
        return None
    frames = []
    for _ in range(start, index + 3):
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    return _tiny_mark_in_frames(frames, start, index, box)


def _tiny_mark_in_frames(frames, start, index, box):
    x, y, width, height = box
    observed = 0
    located = False
    repeated = False
    for neighbor, frame in enumerate(frames, start):
        tile = frame[max(0, y - 1):y + height + 1, max(0, x - 1):x + width + 1]
        if tile.size == 0:
            continue
        gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
        present = np.count_nonzero(gray >= 65) >= max(2, (width * height + 1) // 2)
        if neighbor == index:
            located = present
        else:
            observed += 1
            repeated = repeated or present
    if not located:
        return None
    if repeated:
        return True
    return False if observed >= 2 else None
