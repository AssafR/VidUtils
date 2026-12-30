"""Sequential decoding and bounded video sampling."""

from dataclasses import dataclass
from fractions import Fraction
from math import isfinite
from pathlib import Path
import warnings

import av
import numpy as np


@dataclass(frozen=True)
class VideoSample:
    seconds: float
    pts: int
    image: np.ndarray


TRANSPORT_STREAM_SUFFIXES = {".ts", ".mts", ".m2ts"}


def nominal_frame_grid(container, stream):
    """Return nominal FPS and the estimated frame count used to schedule seeks."""
    rate = stream.average_rate or stream.base_rate
    if rate is None or rate <= 0:
        return 0., 0
    duration = (Fraction(container.duration, av.time_base) if container.duration
                else (stream.duration or 0) * (stream.time_base or 0))
    return float(rate), stream.frames or round(duration * rate)


def _stream_clock(stream):
    if stream.time_base is None:
        raise ValueError("Video stream has no time base")
    return stream.time_base, stream.start_time or 0


def _seek(container, stream, seconds, time_base, origin):
    container.seek(origin + int(seconds / time_base), backward=True, any_frame=False, stream=stream)


def _presentation_time(frame, time_base, origin):
    return frame.pts * (frame.time_base or time_base) - origin * time_base


def iter_decoded_frames(container, stream, *, on_error, on_packet=None):
    """Decode one stream in presentation order, including the drain packet."""
    for packet in container.demux(stream):
        if on_packet is not None and packet.size:
            on_packet(packet)
        try:
            yield from packet.decode()
        except av.error.InvalidDataError as exc:
            packet.is_corrupt = True
            on_error(packet.pts, exc)


iter_video_frames = iter_decoded_frames


def iter_probe_frames(container, stream):
    """Continue past rejected packets when sampling the edges of a capture."""
    def warn(pts, error):
        warnings.warn(f"Skipped invalid video packet at PTS {pts} during trim detection: {error}",
                      RuntimeWarning, stacklevel=2)

    yield from iter_decoded_frames(container, stream, on_error=warn)


def read_video_window(container, stream, start, count, *, lead_in=2, retry_lead_in=5,
                      max_lateness=.25, max_gap=None):
    """Return up to count BGR frames with PTS and stream-relative seconds.

    Start decoding before the target to recover codec headers. Retry incomplete
    windows once from farther back and keep the longer read. The caller owns
    the open container. The stream's current decode position is replaced.
    """
    if not all(map(isfinite, (start, lead_in, max_lateness))) or min(start, lead_in, max_lateness) < 0:
        raise ValueError("Expected nonnegative, finite target, lead-in and lateness")
    if count < 1 or (max_gap is not None and (not isfinite(max_gap) or max_gap <= 0)) or (retry_lead_in is not None
                     and (not isfinite(retry_lead_in) or retry_lead_in < lead_in)):
        raise ValueError("Expected a positive frame count and a retry lead-in at least as long as the first")
    time_base, origin = _stream_clock(stream)
    rate = stream.average_rate or 25
    # Allow decoder reordering after the expected end of the window.
    packet_deadline = start + max_lateness + count / rate + 2
    best = []
    for seek_time in dict.fromkeys(max(0, start - delay)
                                  for delay in (lead_in, retry_lead_in) if delay is not None):
        frames = []
        limit_reached = False
        try:
            _seek(container, stream, seek_time, time_base, origin)
            for packet in container.demux(stream):
                if (packet.dts is not None and packet.dts * (packet.time_base or time_base)
                        - origin * time_base > packet_deadline):
                    break
                try:
                    decoded = packet.decode()
                except av.error.InvalidDataError:
                    continue  # Initial packets can precede usable codec headers.
                for frame in decoded:
                    if frame.pts is None or frame.is_corrupt:
                        continue
                    seconds = _presentation_time(frame, time_base, origin)
                    if seconds < start:
                        continue
                    late = not frames and seconds > start + max_lateness
                    gap = frames and max_gap is not None and seconds - frames[-1].seconds > max_gap
                    if seconds > packet_deadline or late or gap:
                        limit_reached = True
                        break
                    frames.append(VideoSample(float(seconds), frame.pts, frame.to_ndarray(format="bgr24")))
                    if len(frames) == count:
                        return frames
                if limit_reached:
                    break
        except (OSError, av.FFmpegError):
            pass
        if len(frames) > len(best):
            best = frames
    return best


def read_indexed_window(container, stream, index, count, fps):
    """Adapt nominal frame indices to PTS and stop at a decoded gap."""
    rate = Fraction(fps).limit_denominator(100000)
    samples = read_video_window(container, stream, index / rate,
                                count, max_lateness=1 / rate,
                                max_gap=Fraction(3, 2) / rate)
    frames = []
    for sample in samples:
        if round((sample.seconds - samples[0].seconds) * fps) != len(frames):
            break
        frames.append(sample.image)
    return frames


def sample_video(video: Path, start: float, end: float, interval: float):
    """Yield BGR frames at or after sample times inside the inclusive window."""
    if not all(map(isfinite, (start, end, interval))) or not 0 <= start <= end or interval <= 0:
        raise ValueError("Expected a finite, ordered time window and positive sample interval")
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        time_base, origin = _stream_clock(stream)
        _seek(container, stream, start, time_base, origin)
        slot = 0
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            seconds = float(_presentation_time(frame, time_base, origin))
            if seconds > end:
                break
            if seconds < start + slot * interval:
                continue
            yield VideoSample(seconds, frame.pts, frame.to_ndarray(format="bgr24"))
            slot = max(slot + 1, int((seconds - start) / interval) + 1)
