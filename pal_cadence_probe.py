"""Exploratory field cadence traces for consecutively decoded clips."""

import argparse
import csv
from contextlib import contextmanager
from pathlib import Path
import random

import av
import cv2
import numpy as np

from crop_video import stratified_frame_indices
from video_sampling import TRANSPORT_STREAM_SUFFIXES, nominal_frame_grid, read_indexed_window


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bottom-crop", type=int, default=16)
    parser.add_argument("--windows", type=int, default=12)
    parser.add_argument("--window-frames", type=int, default=51)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--full-scan", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    controls = {
        "2-2": [i // 2 for i in range(40)],
        "2-2-shifted": [(i + 1) // 2 for i in range(40)],
        "field-rate": list(range(40)),
        "repeat-3-2": [i for i in range(16) for _ in range(3 - i % 2)],
        "static": [0] * 40,
    }
    for name, pattern in controls.items():
        directory = args.output / name
        directory.mkdir(exist_ok=True)
        frames = list(synthetic_frames(pattern))
        for i, frame in enumerate(frames):
            if not cv2.imwrite(str(directory / f"{i:03}.png"), frame):
                raise OSError(f"Cannot write control {name}, frame {i}")
        write_trace(args.output / f"{name}.csv", measure_field_window(frames))

    if not args.full_scan:
        fps, windows = sample_luma_windows(args.clip, count=args.windows,
                                           length=args.window_frames, seed=args.seed)
        for crop in sorted({0, args.bottom_crop}):
            write_trace(args.output / f"clip-crop-{crop}.csv",
                        measure_sampled_windows(windows, fps=fps, bottom_crop=crop))
        count = sum(len(frames) for _, frames in windows)
        print(f"Sampled {count} decoded frames in {len(windows)} windows "
              f"({fps:g} nominal fps). Start frames: {[start for start, _ in windows]}")
        return

    for crop in sorted({0, args.bottom_crop}):
        with decode_luma(args.clip) as (fps, frames):
            count = 0

            def timed_rows():
                nonlocal count
                for row in measure_field_window(frames, bottom_crop=crop):
                    count += 1
                    if fps > 0:
                        row["nominal_seconds"] = row["frame"] / fps
                    if count % 5000 == 0:
                        print(f"Crop {crop}: {count} frames", flush=True)
                    yield row

            write_trace(args.output / f"clip-crop-{crop}.csv", timed_rows())
            if not count:
                raise ValueError(f"No decoded frames in {args.clip}")
            print(f"Crop {crop}: {count} decoded frames, {fps:g} nominal fps", flush=True)
    print("Stratified review anchors:", stratified_frame_indices(count, min(5, count)))


if __name__ == "__main__":
    main()
