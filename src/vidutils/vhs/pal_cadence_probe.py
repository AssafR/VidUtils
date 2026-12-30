"""Exploratory field cadence traces for consecutively decoded clips."""

import csv
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
import random

import av
import cv2
import numpy as np

from vidutils.core.video_sampling import TRANSPORT_STREAM_SUFFIXES, nominal_frame_grid, read_indexed_window


def measure_field_window(frames, *, bottom_crop=0):
    """Yield luma differences and weave residuals indexed by decoded frame."""
    previous = None
    for index, frame in enumerate(frames):
        if not 0 <= bottom_crop <= frame.shape[0] - 4:
            raise ValueError("Bottom crop leaves too few rows")
        # Preserve row parity and use equal field heights.
        height = (frame.shape[0] - bottom_crop) // 2 * 2
        even, odd = frame[:height:2].astype(np.float32), frame[1:height:2].astype(np.float32)

        def weave(e, o):
            # Predict a row from the two bracketing rows of the other parity.
            return float((np.abs(o[:-1] - (e[:-1] + e[1:]) / 2).mean()
                          + np.abs(e[1:] - (o[:-1] + o[1:]) / 2).mean()) / 2)

        row = {"frame": index, "within": weave(even, odd)}
        if previous is not None:
            pe, po = previous
            row.update(even_delta=float(np.abs(even - pe).mean()),
                       odd_delta=float(np.abs(odd - po).mean()),
                       top_first_cross=weave(even, po),
                       bottom_first_cross=weave(pe, odd))
        yield row
        previous = even, odd


def synthetic_frames(pattern, *, bottom_first=False):
    """Weave fields from a known sequence of progressively rendered instants."""
    y, x = np.indices((128, 256))
    background = (55 + y // 8).astype(np.uint8)
    for a, b in zip(pattern[::2], pattern[1::2]):
        image = background.copy()
        for parity, instant in enumerate((b, a) if bottom_first else (a, b)):
            pos = 16 + instant * 4
            mask = (x >= pos + y // 5) & (x < pos + y // 5 + 45) & (y > 22) & (y < 105)
            picture = np.where(mask, 160 + ((x - pos + y) % 19) * 4, background)
            image[parity::2] = picture[parity::2]
        yield image


@contextmanager
def decode_luma(path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        def frames():
            while True:
                ok, frame = capture.read()
                if not ok:
                    return
                yield cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        yield fps, frames()
    finally:
        capture.release()


def _window_starts(total, count, length, seed, exclude=()):
    count = min(count, max(1, total // length))
    rng = random.Random(seed)
    starts = []
    for i in range(count):
        start = i * total // count
        ranges = [(start, max(start, (i + 1) * total // count - length))]
        for used_start, used_end in exclude:
            # These intervals contain candidate starts, inclusive. Exclude
            # every start whose length-frame window overlaps a prior sample.
            ranges = [(lo, hi) for a, b in ranges for lo, hi in (
                (a, min(b, used_start - length)), (max(a, used_end), b)
            ) if lo <= hi]
        choices = sum(hi - lo + 1 for lo, hi in ranges)
        if choices:
            offset = rng.randrange(choices)
            for lo, hi in ranges:
                if offset <= hi - lo:
                    starts.append(lo + offset)
                    break
                offset -= hi - lo + 1
    return starts


def presentation_fps(path, nominal):
    """Check the playback rate separately from the grid OpenCV uses for frame seeks."""
    if not nominal or nominal <= 0:
        return nominal
    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            rate = stream.guessed_rate
            if not rate or rate <= 0 or float(rate) == nominal:
                return nominal
            # MKV average_rate can be skewed by a very short opening interval.
            # Require supporting decoded PTS before using FFmpeg's alternate rate.
            times = [float(frame.pts * frame.time_base)
                     for frame in islice(container.decode(stream), 91)
                     if frame.pts is not None and frame.time_base]
    except (OSError, av.error.FFmpegError, IndexError):
        return nominal
    if len(times) < 12:
        return nominal
    deltas = np.diff(times)
    # Allow for millisecond quantization. Ignore isolated switches/dropouts.
    typical = np.median(deltas)
    steady = deltas[np.abs(deltas - typical) <= .00101]
    if len(steady) * 5 < len(deltas) * 4:
        return nominal
    interval = float(steady.mean())
    if abs(interval * float(rate) - 1) < .005 and abs(interval * nominal - 1) > .005:
        return float(rate)
    return nominal


def sample_luma_windows(path, *, count=12, length=51, seed=0, exclude=(), progress=None):
    """Return nominal fps and bounded, independently decoded frame windows."""
    if count < 1 or length < 2:
        raise ValueError("Expected a positive window count and at least two frames per window")
    capture = container = None
    try:
        if Path(path).suffix.lower() in TRANSPORT_STREAM_SUFFIXES:
            container = av.open(str(path))
            if not container.streams.video:
                raise ValueError(f"No video stream in {path}")
            stream = container.streams.video[0]
            fps, total = nominal_frame_grid(container, stream)
            if not fps:
                raise ValueError(f"No nominal video frame rate in {path}")
        else:
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                raise ValueError(f"Cannot open {path}")
            fps = capture.get(cv2.CAP_PROP_FPS)
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        windows = []
        starts = _window_starts(total, count, length, seed, exclude)
        for completed, start in enumerate(starts, 1):
            if container is not None:
                frames = read_indexed_window(container, stream, start, length, fps)
            else:
                frames = []
                if not start or capture.set(cv2.CAP_PROP_POS_FRAMES, start):
                    for _ in range(length):
                        ok, frame = capture.read()
                        if not ok:
                            break
                        frames.append(frame)
            if frames:
                windows.append((start, [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames]))
            if progress is not None:
                progress(completed, len(starts))
        if not windows and not exclude:
            raise ValueError(f"No sampled frames decoded in {path}")
        return fps, windows
    finally:
        if container is not None:
            container.close()
        if capture is not None:
            capture.release()


def measure_sampled_windows(windows, *, fps=0, bottom_crop=16):
    """Measure each window independently and retain source frame indices."""
    for start, frames in windows:
        for row in measure_field_window(frames, bottom_crop=bottom_crop):
            row["frame"] += start
            if fps > 0:
                row["nominal_seconds"] = row["frame"] / fps
            yield row


def write_trace(path, rows):
    columns = ("frame", "nominal_seconds", "within", "even_delta", "odd_delta",
               "top_first_cross", "bottom_first_cross")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
