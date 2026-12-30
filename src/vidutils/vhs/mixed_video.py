"""Cut each contiguous decoded raster into an independent edit master."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import chain, groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import av

from vidutils.core.path_utils import publish_file
from vidutils.core.video_sampling import iter_video_frames


@dataclass
class Segment:
    path: str
    start: int
    width: int
    height: int
    first_pts: float | None = None
    last_pts: float | None = None
    start_seconds: float = 0
    end_seconds: float = 0
    frames: int = 0
    interlaced: int = 0
    corrupt: int = 0
    estimated_intervals: int = 0
    gaps: int = 0
    audio_start: float | None = None
    audio_end: float | None = None
    audio_samples: int = 0
    written: bool = False
    end: int = field(init=False)
    video_duration: float = 0
    observed_fps: float | None = None
    source_sar: str | None = None
    output_sar: str | None = None
    audio_duration: float | None = None
    measured_audio_offset: float | None = None
    measured_end_difference: float | None = None
    warnings: list[str] = field(default_factory=list)


def _time(frame):
    if frame.pts is not None and frame.time_base:
        return frame.pts * frame.time_base
    return None


def _pictures(frames):
    """Give each returned picture a half-open interval, with one picture of lookahead."""
    frames = iter(frames)
    current = next(frames, None)
    if current is None:
        raise ValueError("No video pictures decoded")
    start = _time(current) or Fraction(0)
    # Before a usable delta, prefer the decoded duration to a guessed cadence.
    step = None
    pending = [current]
    for following in frames:
        stop = _time(following)
        # Look through repeated or missing PTS to the next usable anchor.
        # A strictly increasing millisecond clock is required by the MKV writer.
        if stop is None or stop - start < Fraction(len(pending), 1000):
            pending.append(following)
            if len(pending) <= 16:
                continue
            step = step or _duration(pending[0])
            yield pending.pop(0), start, start + step, True
            start += step
            continue

        interval = (stop - start) / len(pending)
        if interval <= Fraction(1, 10):
            step = interval
        for frame in pending:
            yield frame, start, start + interval, len(pending) > 1
            start += interval
        pending = [following]

    for current in pending:
        step = step or _duration(current)
        yield current, start, start + step, True
        start += step


def _duration(frame):
    if getattr(frame, "duration", 0) and frame.time_base and frame.duration > 0:
        return frame.duration * frame.time_base
    # Only for a broken opening clock or a one-picture file. Reported as estimated.
    return Fraction(1, 25)


def _size(picture):
    frame = picture[0]
    return frame.width, frame.height


def _part_name(prefix, number, width, height):
    """Identify common capture rasters independently of cadence and timestamps."""
    suffix = ""
    if width in (704, 720):
        suffix = {576: "_PAL", 480: "_NTSC"}.get(height, "")
    return f"{prefix}_{number:03d}_{width}x{height}{suffix}.mkv"


@contextmanager
def _destination(run, write):
    output = Path(run.path)
    if not write:
        yield None
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(str(output))
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "part.mkv"
        with av.open(str(staged), "w") as writer:
            yield writer
        _verify(staged, run)
        publish_file(staged, output)
        run.written = True


def _consume_run(run, pictures, video, audio, write):
    first = next(pictures)
    origin = first[1]
    run.start_seconds = float(origin)
    run.source_sar = str(video.sample_aspect_ratio or "") or None
    with _destination(run, write) as writer:
        if writer:
            encoder = _video_stream(writer, first[0], video, first[2] - origin)
            sound = audio.add_stream(writer) if audio else None
        for frame, start, stop, estimated in chain((first,), pictures):
            pts = _time(frame)
            if pts is not None:
                if run.first_pts is None:
                    run.first_pts = float(pts)
                run.last_pts = float(pts)
            run.frames += 1
            run.end_seconds = float(stop)
            run.interlaced += int(frame.interlaced_frame)
            run.corrupt += int(frame.is_corrupt)
            run.estimated_intervals += int(estimated or pts is None or start != pts)
            run.gaps += int(stop - start > Fraction(1, 10))
            if writer:
                frame.time_base = encoder.codec_context.time_base
                frame.pts = round((start - origin) / frame.time_base)
                frame.duration = round((stop - start) / frame.time_base)
                for packet in encoder.encode(frame):
                    writer.mux(packet)
                if audio:
                    audio.copy_until(writer, sound, origin, stop, run)
        run.end = run.start + run.frames
        run.video_duration = run.end_seconds - run.start_seconds
        if run.frames > 1 and run.first_pts is not None and run.last_pts > run.first_pts:
            run.observed_fps = (run.frames - 1) / (run.last_pts - run.first_pts)
        if writer:
            for stream in (encoder, sound):
                if stream is not None:
                    for packet in stream.encode(None):
                        writer.mux(packet)


def _process(source, output_dir, prefix, write):
    source = Path(source).resolve(strict=True)
    directory = Path(output_dir).resolve() if output_dir else source.parent
    prefix = source.stem if prefix is None else prefix
    if not prefix or Path(prefix).name != prefix or prefix in (".", ".."):
        raise ValueError("Expected a filename prefix")
    report = {"source": str(source), "decode_errors": 0, "segments": [], "complete": False}

    def invalid(pts, error):
        report["decode_errors"] += 1
        report.setdefault("first_error", f"Packet PTS {pts}: {error}")

    with ExitStack() as stack:
        container = stack.enter_context(av.open(str(source)))
        if not container.streams.video:
            raise ValueError("No video stream")
        video = container.streams.video[0]
        report["reported_rate"] = str(video.average_rate) if video.average_rate else None
        report["audio"] = bool(container.streams.audio)
        audio = None
        if write and report["audio"]:
            original = stack.enter_context(av.open(str(source)))
            audio = AudioCursor(original)
        frames = iter_video_frames(container, video, on_error=invalid)
        index = 0
        for number, (size, pictures) in enumerate(groupby(_pictures(frames), _size), 1):
            width, height = size
            output = directory / _part_name(prefix, number, width, height)
            if output == source:
                raise ValueError("Output would replace source")
            run = Segment(str(output), index, width, height)
            report["segments"].append(run)
            _consume_run(run, pictures, video, audio, write)
            index = run.end
            _diagnose(run, report["audio"], write)
        report["complete"] = True
    return report


def scan(source, *, output_dir=None, prefix=None):
    """Inspect all decoded pictures without creating media files."""
    return _process(source, output_dir, prefix, False)


def split(source, *, output_dir=None, prefix=None):
    """Write one lossless file per consecutive run of equal dimensions."""
    return _process(source, output_dir, prefix, True)


def _diagnose(run, has_audio, write):
    if write and run.source_sar and run.source_sar != run.output_sar:
        run.warnings.append(f"Check pixel aspect ratio. Source SAR {run.source_sar}, output {run.output_sar}.")
    if run.frames < 10:
        run.warnings.append("Short run retained")
    if run.corrupt:
        run.warnings.append("Decoder marked pictures corrupt")
    if run.gaps or run.estimated_intervals:
        run.warnings.append("Check timing and audio alignment. Gaps or estimated intervals present.")
    if has_audio and write:
        if not run.audio_samples:
            run.warnings.append("No audio samples in video interval")
        elif max(abs(run.measured_audio_offset), abs(run.measured_end_difference)) > .05:
            run.warnings.append("Audio boundary differs from video by more than 50 ms")


def _video_stream(writer, frame, source, interval):
    # The muxer needs a nominal duration for the last picture. Actual PTS drive playback.
    if interval > Fraction(1, 10):
        interval = _duration(frame)
    stream = writer.add_stream("ffv1", rate=1 / interval)
    context = stream.codec_context
    context.width, context.height = frame.width, frame.height
    context.pix_fmt = frame.format.name
    context.time_base = Fraction(1, 1000)
    context.color_range = frame.color_range
    context.colorspace = frame.colorspace
    context.color_primaries = frame.color_primaries
    context.color_trc = frame.color_trc
    if source.sample_aspect_ratio:
        context.sample_aspect_ratio = source.sample_aspect_ratio
    return stream


class AudioCursor:
    """Read the first audio stream once, retaining the block across each cut."""

    def __init__(self, container):
        stream = container.streams.audio[0]
        self.rate = stream.codec_context.sample_rate
        self.layout = stream.codec_context.layout.name
        self.blocks = self._blocks(container, stream)
        self.block = next(self.blocks, None)

    def _blocks(self, container, stream):
        packed = av.AudioResampler(format="s32", layout=self.layout, rate=self.rate)
        previous_end = None
        for frame in container.decode(stream):
            if _time(frame) is None:
                raise ValueError("Cannot locate audio without presentation timestamps")
            for block in packed.resample(frame):
                at = round(_time(block) * self.rate)
                # MKV millisecond quantization can otherwise shift a continuous block
                # by dozens of samples at a cut. Preserve actual larger gaps.
                if previous_end is not None and abs(at - previous_end) <= self.rate // 1000:
                    at = previous_end
                previous_end = at + block.samples
                yield at, block.to_ndarray().reshape(-1, len(block.layout.channels))

    def add_stream(self, writer):
        return writer.add_stream("pcm_s32le", rate=self.rate, layout=self.layout)

    def copy_until(self, writer, stream, origin, stop, run):
        first = round(origin * self.rate)
        limit = round(stop * self.rate)
        while self.block is not None:
            at, samples = self.block
            if at >= limit:
                break
            left = max(first - at, 0)
            right = min(limit - at, len(samples))
            if right > left:
                part = av.AudioFrame.from_ndarray(samples[left:right].reshape(1, -1),
                                                  format="s32", layout=self.layout)
                part.sample_rate = self.rate
                part.time_base = Fraction(1, self.rate)
                part.pts = at + left - first
                if run.audio_start is None:
                    run.audio_start = part.pts / self.rate
                run.audio_end = (part.pts + part.samples) / self.rate
                run.audio_samples += part.samples
                for packet in stream.encode(part):
                    writer.mux(packet)
            if right < len(samples):
                self.block = at + right, samples[right:]
                break
            self.block = next(self.blocks, None)


def _verify(path, run):
    """FFV1 has one packet per picture. Check the closed mux without another full decode."""
    count = 0
    with av.open(str(path)) as result:
        video = result.streams.video[0]
        run.output_sar = str(video.sample_aspect_ratio or "") or None
        if (video.codec_context.width, video.codec_context.height) != (run.width, run.height):
            raise ValueError(f"Unexpected output dimensions for {run.path}")
        previous = None
        audio_samples = 0
        for packet in result.demux():
            if packet.size and packet.stream.type == "audio":
                audio_samples += packet.size // (4 * packet.stream.codec_context.channels)
                timestamp = float(packet.pts * packet.time_base)
                if run.measured_audio_offset is None:
                    run.measured_audio_offset = timestamp
                run.audio_duration = audio_samples / packet.stream.codec_context.sample_rate
                run.measured_end_difference = timestamp + float(packet.duration * packet.time_base) - run.video_duration
                continue
            if not packet.size:
                continue
            if packet.pts is None or (previous is not None and packet.pts <= previous):
                raise ValueError(f"Invalid output timestamps for {run.path}")
            previous = packet.pts
            count += 1
    if audio_samples != run.audio_samples:
        raise ValueError(f"Expected {run.audio_samples} audio samples, muxed {audio_samples}")
    if count != run.frames:
        raise ValueError(f"Expected {run.frames} pictures, muxed {count} for {run.path}")
