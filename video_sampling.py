"""Bounded sampling in video-stream-relative presentation time."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import av
import numpy as np


@dataclass(frozen=True)
class VideoSample:
    seconds: float
    pts: int
    image: np.ndarray


def sample_video(video: Path, start: float, end: float, interval: float):
    """Yield BGR frames at or after sample times inside the inclusive window."""
    if not all(map(isfinite, (start, end, interval))) or not 0 <= start <= end or interval <= 0:
        raise ValueError("Expected a finite, ordered time window and positive sample interval")
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        time_base = stream.time_base
        if time_base is None:
            raise ValueError("Video stream has no time base")
        origin = stream.start_time or 0
        container.seek(origin + int(start / time_base), backward=True, stream=stream)
        slot = 0
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            seconds = float(frame.pts * (frame.time_base or time_base) - origin * time_base)
            if seconds > end:
                break
            if seconds < start + slot * interval:
                continue
            yield VideoSample(seconds, frame.pts, frame.to_ndarray(format="bgr24"))
            slot = max(slot + 1, int((seconds - start) / interval) + 1)
