"""Detect resolution changes by decoding and remux the original compressed video."""

from collections import deque
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import chain, groupby, islice
from heapq import heappop, heappush
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import av
from tqdm import tqdm

from vidutils.core.path_utils import publish_file
from vidutils.core.time_utils import format_hms
from vidutils.core.video_sampling import iter_decoded_frames


@dataclass
class PictureRange:
    first_frame: int
    last_frame: int
    first_seconds: float
    last_seconds: float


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
    skipped_frames: int = 0
    video_packets: int = 0
    video_codec: str | None = None
    copy_start_seconds: float | None = None
    interlaced: int = 0
    corrupt: int = 0
    decode_errors: int = 0
    estimated_intervals: int = 0
    gaps: int = 0
    audio_start: float | None = None
    audio_end: float | None = None
    audio_codec: str | None = None
    audio_packets: int = 0
    repeated_audio_packets: int = 0
    repeated_audio_seconds: float = 0
    audio_samples: int = 0
    silence_samples: int = 0
    silence_seconds: float = 0
    unresolved_audio_start: float | None = None
    written: bool = False
    end: int = field(init=False)
    video_duration: float = 0
    observed_fps: float | None = None
    nominal_rate: str | None = None
    source_sar: str | None = None
    output_sar: str | None = None
    audio_duration: float | None = None
    measured_audio_offset: float | None = None
    measured_end_difference: float | None = None
    warnings: list[str] = field(default_factory=list)
    issues: dict[str, list[PictureRange]] = field(default_factory=dict)

    def mark(self, issue, index, start):
        ranges = self.issues.setdefault(issue, [])
        if ranges and ranges[-1].last_frame + 1 == index:
            ranges[-1].last_frame = index
            ranges[-1].last_seconds = float(start)
        else:
            ranges.append(PictureRange(index, index, float(start), float(start)))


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


def _consume_run(run, pictures, video, audio, write, packets, advance):
    pictures = iter(pictures)
    first = next(pictures)
    run.start_seconds = float(first[1])
    run.video_codec = video.codec_context.name
    run.source_sar = str(video.sample_aspect_ratio or "") or None

    def measured():
        for frame, start, stop, estimated in chain((first,), pictures):
            pts = _time(frame)
            if pts is not None:
                if run.first_pts is None:
                    run.first_pts = float(pts)
                run.last_pts = float(pts)
            run.frames += 1
            run.end_seconds = float(stop)
            run.interlaced += int(frame.interlaced_frame)
            index = run.start + run.frames - 1
            if frame.is_corrupt:
                run.corrupt += 1
                run.mark("Corrupt video", index, start)
            if estimated or pts is None or start != pts:
                run.estimated_intervals += 1
                run.mark("Estimated video timing", index, start)
            if stop - start > Fraction(1, 10):
                run.gaps += 1
                run.mark("Long video interval", index, start)
            yield frame, start, stop, estimated

    frames = measured()
    for picture in frames:
        if picture[0].key_frame and not picture[0].is_corrupt and packets.is_key(picture[0]):
            break
        run.skipped_frames += 1
        if advance:
            advance(run, picture[2], skipped=True)
    else:
        run.end = run.start + run.frames
        return

    origin = picture[1]
    run.copy_start_seconds = float(origin)
    opening = list(islice(chain((picture,), frames), 25 if write else 1))
    with _destination(run, write) as writer:
        if writer:
            copy = VideoCopy(writer, video, packets, opening, origin, run)
            sound = audio.add_stream(writer) if audio else None
            run.audio_codec = audio.codec if sound else None
        for index, (frame, start, stop, _) in enumerate(chain(opening, frames), run.start + run.skipped_frames):
            if writer:
                copy.push(frame, start, stop, index)
                if audio:
                    audio.copy_until(writer, sound, origin, stop, run)
            if advance:
                advance(run, stop)
        run.end = run.start + run.frames
        run.video_duration = run.end_seconds - run.copy_start_seconds
        if run.frames > 1 and run.first_pts is not None and run.last_pts > run.first_pts:
            run.observed_fps = (run.frames - 1) / (run.last_pts - run.first_pts)
        if writer:
            copy.finish()


@contextmanager
def _progress(container, video, write, report, audio):
    """Estimate progress from media time when frame counts are absent or misleading."""
    if video.duration and video.duration > 0 and video.time_base:
        duration = float(video.duration * video.time_base)
    else:
        duration = (container.duration or 0) / av.time_base
    # Never multiply the header rate by duration on a mixed capture.
    by_time = duration > 0
    total = duration if by_time else video.frames or None
    label = "Splitting" if write else "Scanning"
    bar_format = "{desc}: {percentage:3.0f}%|{bar}| elapsed {elapsed}, ETA {remaining}{postfix}"
    with tqdm(desc=label, total=total, unit="s" if by_time else "frame",
              dynamic_ncols=True, bar_format=bar_format if total else None) as bar:
        origin = None
        count = dropped = 0
        action = "copied" if write else "planned"

        def advance(run, stop, *, skipped=False):
            nonlocal count, dropped, origin
            if origin is None:
                origin = run.start_seconds
            count += 1
            dropped += int(skipped)
            position = float(stop) - origin if by_time else count
            if bar.total and position > bar.total + .1:
                # Continue counting if the advertised duration ends early.
                bar.total = None
                bar.bar_format = None
            segments = len(report["segments"])
            errors = report["decode_errors"]
            detail = (f"{count:,} frames, {run.width}x{run.height}, segments={segments}"
                      f" | V {action}={count - dropped:,} dropped={dropped:,} errors={errors:,}")
            if audio is not None:
                rejected = report["audio_decode_errors"] + audio.skipped
                detail += f" | A copied={audio.copied:,} dropped={rejected:,} repeated={audio.repeated:,}"
                if audio.silence:
                    detail += f" silence={audio.silence:,} samples"
            # tqdm truncates the rightmost counters once the bar shrinks to one cell.
            if bar.ncols and len(detail) + 48 > bar.ncols:
                detail = (f"{count}f {run.width}x{run.height} seg={segments}"
                          f" V {action[0]}={count - dropped} d={dropped} e={errors}")
                if audio is not None:
                    detail += f" A c={audio.copied} d={rejected} r={audio.repeated}"
                    if audio.silence:
                        detail += f" sil={audio.silence}"
            bar.set_postfix_str(detail, refresh=count == run.start + 1)
            bar.update(max(0, position - bar.n))

        yield advance
        if bar.total:
            bar.total = bar.n


def _process(source, output_dir, prefix, write, show_progress):
    source = Path(source).resolve(strict=True)
    directory = Path(output_dir).resolve() if output_dir else source.parent
    prefix = source.stem if prefix is None else prefix
    if not prefix or Path(prefix).name != prefix or prefix in (".", ".."):
        raise ValueError("Expected a filename prefix")
    report = {"source": str(source), "decode_errors": 0, "audio_decode_errors": 0,
              "segments": [], "complete": False}

    def invalid(pts, error):
        report["decode_errors"] += 1
        location = f"Packet PTS {pts}"
        if pts is not None and video.time_base:
            location += f" (source clock {format_hms(float(pts * video.time_base), 3)})"
        report.setdefault("first_error", f"{location}: {error}")

    def invalid_audio(pts, error):
        report["audio_decode_errors"] += 1
        report.setdefault("first_audio_error", f"Audio packet PTS {pts}: {error}")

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
            audio = AudioCursor(original, on_error=invalid_audio)
        packets = PacketWindow(video)
        frames = iter_decoded_frames(container, video, on_error=invalid,
                                     on_packet=packets.remember)
        pictures_by_time = _pictures(frames)
        advance = None
        if show_progress:
            advance = stack.enter_context(_progress(container, video, write, report, audio))
        index = 0
        previous_errors = 0
        for number, (size, pictures) in enumerate(groupby(pictures_by_time, _size), 1):
            width, height = size
            output = directory / _part_name(prefix, number, width, height)
            if output == source:
                raise ValueError("Output would replace source")
            run = Segment(str(output), index, width, height)
            report["segments"].append(run)
            _consume_run(run, pictures, video, audio, write, packets, advance)
            # Packet errors are observed during decoder lookahead. They can
            # affect either side of a cut; never infer a missing frame count.
            run.decode_errors = report["decode_errors"] - previous_errors
            previous_errors = report["decode_errors"]
            index = run.end
            _diagnose(run, report["audio"], write)
        report["complete"] = True
    return report


def verify_plan(plan, result):
    """Require the same decoded cuts and retain damage seen in either pass."""
    def boundaries(report):
        return [(r.start, r.end, r.width, r.height, r.skipped_frames) for r in report["segments"]]

    if boundaries(result) != boundaries(plan):
        raise ValueError("Resolution boundaries changed between scan and split")
    # Scan and split can reject the same packet. Report the larger count once.
    if plan["decode_errors"] > result["decode_errors"]:
        result["decode_errors"] = plan["decode_errors"]
        result["first_error"] = plan["first_error"]
    for scanned, written in zip(plan["segments"], result["segments"], strict=True):
        if "Corrupt video" in scanned.issues and "Corrupt video" not in written.issues:
            written.issues["Corrupt video"] = scanned.issues["Corrupt video"]
            written.warnings.extend(_issue_warnings(written, "Corrupt video", "During scan: "))
        written.corrupt = max(written.corrupt, scanned.corrupt)
        written.decode_errors = max(written.decode_errors, scanned.decode_errors)


def scan(source, *, output_dir=None, prefix=None, progress=False):
    """Inspect all decoded pictures without creating media files."""
    return _process(source, output_dir, prefix, False, progress)


def split(source, *, output_dir=None, prefix=None, progress=False):
    """Remux consecutive equal-size runs from their first independent picture."""
    return _process(source, output_dir, prefix, True, progress)


def _location(run, span):
    origin = run.copy_start_seconds
    if origin is None or span.first_seconds < origin:
        origin, clock = 0, "source clock"
    else:
        clock = "part"
    first = format_hms(span.first_seconds - origin, 3)
    if span.first_frame == span.last_frame:
        return f"frame {span.first_frame} ({clock} {first})"
    last = format_hms(span.last_seconds - origin, 3)
    return f"frames {span.first_frame}–{span.last_frame} ({clock} {first}–{last})"


def _issue_warnings(run, issue, prefix=""):
    spans = run.issues[issue]
    for span in spans[:5]:
        yield f"{prefix}{issue} at {_location(run, span)}"
    if len(spans) > 5:
        yield f"{prefix}{issue} in {len(spans) - 5} more ranges. See the JSON report for all locations."


def _diagnose(run, has_audio, write):
    if write and run.source_sar and run.source_sar != run.output_sar:
        run.warnings.append(f"Check pixel aspect ratio. Source SAR {run.source_sar}, output {run.output_sar}.")
    if run.frames < 10 and run.copy_start_seconds is not None:
        run.warnings.append("Short run retained")
    for issue in run.issues:
        run.warnings.extend(_issue_warnings(run, issue))
    if has_audio and write and run.written:
        if run.repeated_audio_packets:
            run.warnings.append(f"Repeated {run.repeated_audio_packets} original {run.audio_codec} packets "
                                f"({run.repeated_audio_seconds:.6f} s) across audio gaps")
        if run.silence_samples:
            run.warnings.append(f"Inserted {run.silence_seconds:.6f} s of silence in audio gaps")
        if not run.audio_samples:
            run.warnings.append("No audio samples in video interval")
        else:
            for boundary, offset in (("starts", run.measured_audio_offset), ("ends", run.measured_end_difference)):
                if abs(offset) > .05:
                    direction = "before" if offset < 0 else "after"
                    run.warnings.append(f"Audio {boundary} {abs(offset) * 1000:.0f} ms {direction} video")


def _nominal_rate(opening, source):
    """Estimate the MKV header rate without changing any presentation times."""
    # The final interval can reach across a resolution switch or be estimated at EOF.
    intervals = [end - start for _, start, end, estimated in opening[:-1]
                 if not estimated and Fraction(1, 120) <= end - start <= Fraction(1, 10)]
    if not intervals:
        intervals = [_duration(opening[0][0])]
    typical = median(intervals)
    # Average over timestamp quantization (e.g. 33/34 ms), excluding dropouts.
    near = [step for step in intervals if abs(step - typical) <= Fraction(1, 1000)]
    interval = sum(near) / len(near) if near else typical
    for rate in (source.codec_context.framerate, source.average_rate):
        if rate and rate > 0 and abs(1 / rate - interval) <= Fraction(1, 2000):
            return rate
    return (1 / interval).limit_denominator(1001)


class PacketWindow:
    """Match reordered decoder output to the compressed packets that produced it."""

    def __init__(self, stream):
        stream.codec_context.copy_opaque = True
        self.pending = {}
        self.index = 0

    def remember(self, packet):
        # PyAV keys opaque objects by identity. A fresh tuple avoids shared
        # interned integers across simultaneous video and audio decoders.
        packet.opaque = (self.index,)
        self.pending[self.index] = packet
        self.index += 1
        # Bound the queue even if the decoder rejects a long stretch of the tape.
        self.pending.pop(self.index - 256, None)

    def is_key(self, frame):
        packet = self.pending.get(frame.opaque[0]) if frame.opaque else None
        if packet is None:
            raise ValueError("Cannot match a decoded picture to its compressed packet for stream copy")
        return packet.is_keyframe and not packet.is_corrupt


class VideoCopy:
    """Mux original video in decode order while preserving presentation times."""

    def __init__(self, writer, source, packets, opening, origin, run):
        self.writer = writer
        self.run = run
        self.origin = origin
        self.packets = packets.pending
        self.order = []
        self.clock = Fraction(1, 1000)
        self.stream = writer.add_stream_from_template(source, opaque=True)
        self.stream.time_base = self.clock
        context = self.stream.codec_context
        context.width, context.height = run.width, run.height
        context.framerate = _nominal_rate(opening, source)
        run.nominal_rate = str(context.framerate)
        # Consume increasing presentation times with a 16-picture decode
        # lead. MKV stores PTS only; input DTS can reset halfway through a GOP.
        self.decode_clock = deque(range(-16, 0))
        self.last_index = -1

    def push(self, frame, start, stop, picture_index):
        index = frame.opaque[0] if frame.opaque else None
        if index not in self.packets:
            raise ValueError("Missing source packet for video stream copy")
        self.decode_clock.append(round((start - self.origin) / self.clock))
        heappush(self.order, (index, start, stop, frame.interlaced_frame, picture_index))
        # H.264 may reorder up to 16 pictures. Wait for delayed references.
        if len(self.order) > 32:
            self._mux_first()

    def finish(self):
        while self.order:
            self._mux_first()

    def _mux_first(self):
        index, start, stop, interlaced, picture_index = heappop(self.order)
        if index <= self.last_index:
            raise ValueError("Video packet reordering exceeds the stream-copy window")
        self.last_index = index
        packet = self.packets.pop(index)
        # Some H.264 TS demuxers deliver one packet per field. PyAV associates
        # the returned picture with the first field. Keep its companion too.
        following = self.packets.get(index + 1)
        if (interlaced and packet.stream.codec_context.name == "h264" and following is not None
                and not following.is_keyframe
                and packet.pts is not None and following.pts is not None
                and 0 < (following.pts - packet.pts) * packet.time_base < Fraction(1, 45)
                and (not self.order or self.order[0][0] != index + 1)):
            if following.is_corrupt:
                self.run.mark("Damaged video field", picture_index, start)
                self.run.corrupt += 1
            merged = av.Packet(packet.size + following.size)
            merged.update(bytes(packet) + bytes(self.packets.pop(index + 1)))
            merged.is_keyframe = packet.is_keyframe
            packet = merged
        pts = round((start - self.origin) / self.clock)
        end = round((stop - self.origin) / self.clock)
        dts = self.decode_clock.popleft()
        if dts > pts:
            raise ValueError("Cannot preserve video presentation order at this cut")
        packet.stream = self.stream
        packet.time_base = self.clock
        packet.pts, packet.dts = pts, dts
        packet.duration = max(1, end - pts)
        self.writer.mux(packet)
        self.run.video_packets += 1


@dataclass
class AudioBlock:
    start: int
    samples: int
    packet: av.Packet
    repair: bool = False


class AudioCursor:
    """Validate audio by decoding, but mux the original packets in source time."""

    def __init__(self, container, *, on_error):
        self.stream = container.streams.audio[0]
        context = self.stream.codec_context
        self.rate = context.sample_rate
        self.codec = context.codec.canonical_name
        self.pcm = self.codec.startswith("pcm_")
        # Cumulative across parts. A PCM packet can be sliced into several outputs.
        self.copied = self.skipped = self.repeated = self.silence = 0
        self.unresolved_from = None
        self.blocks = self._blocks(container, on_error)
        self.block = next(self.blocks, None)
        # MP4 can select the MP3 decoder for Layer II audio. Inspect the first
        # validated frame before writing the Matroska codec ID for any part.
        if self.codec == "mp3" and self.block is not None and _is_layer_two(self.block.packet):
            self.codec = "mp2"
        self.offset = 0

    def _blocks(self, container, on_error):
        window = PacketWindow(self.stream)
        previous = None
        source_end = None
        tolerance = self.rate // 1000
        frames = iter_decoded_frames(container, self.stream, on_error=on_error,
                                     on_packet=window.remember)
        for frame in frames:
            packet = window.pending.pop(frame.opaque[0], None) if frame.opaque else None
            if packet is None:
                raise ValueError(f"Cannot match {self.codec} audio to source packets for stream copy")
            if frame.is_corrupt or packet.is_corrupt:
                on_error(frame.pts, "Damaged audio packet")
                continue
            timestamp = _time(frame)
            if timestamp is None:
                on_error(frame.pts, "Missing audio timestamp. Waiting for a usable timestamp.")
                continue
            raw = round(timestamp * self.rate)
            at = raw
            if previous is not None:
                # Compare adjacent source packets. A small oscillator mismatch
                # accumulates against a synthetic sample clock on long tapes.
                end = previous.start + previous.samples
                gap = raw - source_end
                if raw < source_end - previous.samples - tolerance:
                    on_error(frame.pts, "Audio clock reset. Remaining audio is unaligned.")
                    self.unresolved_from = end / self.rate
                    return
                if gap > tolerance:
                    yield from self._fill_gap(previous, end, end + gap)
                elif gap < -tolerance:
                    on_error(frame.pts, "Overlapping audio packet skipped")
                    continue
                elif self.pcm:
                    # Keep sample cuts exact without feeding rounded output
                    # timestamps back into the input discontinuity check.
                    at = end
            source_end = raw + frame.samples
            previous = AudioBlock(at, frame.samples, packet)
            yield previous

    def _fill_gap(self, previous, start, stop):
        """Use only the interval bracketed by two good source timestamps."""
        if self.codec.startswith(("pcm_s", "pcm_f")):
            stride = previous.packet.size // previous.samples
            while start < stop:
                count = min(4096, stop - start)
                yield AudioBlock(start, count, av.Packet(bytes(count * stride)), True)
                start += count
        elif self.codec in ("mp2", "aac", "ac3"):
            # Repeat whole packets only. Never move the next good packet to
            # fill a fraction of a frame, or repeat synthetic material recursively.
            # A Matroska clock rounds 21.333 ms AAC frames to millisecond ticks.
            while start + previous.samples <= stop + self.rate // 1000:
                yield AudioBlock(start, previous.samples, previous.packet, True)
                start += previous.samples

    def add_stream(self, writer):
        if self.block is None:
            return None
        if self.codec != self.stream.codec_context.codec.canonical_name:
            return writer.add_mux_stream(self.codec, rate=self.rate, channels=self.stream.codec_context.channels,
                                         time_base=self.stream.time_base)
        return writer.add_stream_from_template(self.stream, opaque=True)

    def copy_until(self, writer, stream, origin, stop, run):
        first = round(origin * self.rate)
        limit = round(stop * self.rate)
        while self.block is not None and self.block.start < limit:
            block = self.block
            left = max(first - block.start, self.offset)
            right = block.samples
            if self.pcm:
                # PCM can be split by byte offset without changing sample format.
                right = min(limit - block.start, block.samples)
            # Assign a compressed packet to the part containing its starting PTS.
            # An opening packet before a keyframe cut is discarded in full.
            if right > left and (not left or self.pcm):
                if left or right < block.samples:
                    stride = block.packet.size // block.samples
                    packet = av.Packet((right - left) * stride)
                    packet.update(memoryview(block.packet)[left * stride:right * stride])
                else:
                    # The interleaving muxer can retain this packet after the
                    # demuxer has recycled its data. Give it an owned buffer.
                    packet = av.Packet(block.packet.size)
                    packet.update(block.packet)
                # A fresh packet loses the source's random-access flag. A track
                # with no key packets can be skipped entirely during stream copy.
                packet.is_keyframe = self.pcm or block.packet.is_keyframe
                packet.stream = stream
                packet.time_base = Fraction(1, self.rate)
                packet.pts = packet.dts = block.start + left - first
                packet.duration = right - left
                writer.mux(packet)
                if run.audio_start is None:
                    run.audio_start = (block.start + left - first) / self.rate
                run.audio_end = (block.start + right - first) / self.rate
                run.audio_packets += 1
                run.audio_samples += right - left
                if not block.repair:
                    self.copied += 1
                elif self.pcm:
                    self.silence += right - left
                    run.silence_samples += right - left
                    run.silence_seconds = run.silence_samples / self.rate
                else:
                    self.repeated += 1
                    run.repeated_audio_packets += 1
                    run.repeated_audio_seconds += (right - left) / self.rate
            elif not block.repair and self.offset == 0 and right == block.samples:
                self.skipped += 1
            if right < block.samples:
                self.offset = right
                break
            self.offset = 0
            self.block = next(self.blocks, None)
        if self.unresolved_from is not None and float(stop) > self.unresolved_from:
            if run.unresolved_audio_start is None:
                run.unresolved_audio_start = max(float(origin), self.unresolved_from)
                run.warnings.append(f"Audio clock reset. Audio unavailable from {run.unresolved_audio_start:.6f} s "
                                    "on the source clock. Check sync before using this part.")


def _is_layer_two(packet):
    if packet.size < 4:
        return False
    header = memoryview(packet)
    # Eleven sync bits, valid MPEG version, Layer II (10), either CRC flag.
    return header[0] == 0xff and header[1] & 0xfe in (0xfc, 0xf4, 0xe4)


def _verify(path, run):
    """Validate the remux, including its independent opening and audio sample count."""
    count = 0
    with av.open(str(path)) as result:
        video = result.streams.video[0]
        if video.codec_context.name != run.video_codec:
            raise ValueError(f"Video codec changed during stream copy for {run.path}")
        run.output_sar = str(video.sample_aspect_ratio or "") or None
        if (video.codec_context.width, video.codec_context.height) != (run.width, run.height):
            raise ValueError(f"Unexpected output dimensions for {run.path}")
        audio_packets = 0
        for packet in result.demux():
            if packet.size and packet.stream.type == "audio":
                actual = packet.stream.codec_context.codec.canonical_name
                if actual != run.audio_codec:
                    raise ValueError(f"Audio codec changed from {run.audio_codec} to {actual} "
                                     f"during stream copy for {run.path}")
                audio_packets += 1
                timestamp = float(packet.pts * packet.time_base)
                if run.measured_audio_offset is None:
                    run.measured_audio_offset = timestamp
                run.audio_duration = run.audio_samples / packet.stream.codec_context.sample_rate
                run.measured_end_difference = timestamp + float(packet.duration * packet.time_base) - run.video_duration
                continue
            if not packet.size:
                continue
            if packet.pts is None or (not count and not packet.is_keyframe):
                raise ValueError(f"Invalid stream-copy opening or timestamp for {run.path}")
            if not count:
                # Test the opening independently of the original decoder's references.
                opening = packet.decode()
                if not opening:
                    opening = video.codec_context.decode(None)
                if not opening or (opening[0].width, opening[0].height) != (run.width, run.height):
                    raise ValueError(f"Cannot decode the first copied keyframe of {run.path}")
            count += 1
    if audio_packets != run.audio_packets:
        raise ValueError(f"Expected {run.audio_packets} audio packets, muxed {audio_packets}")
    if count != run.video_packets:
        raise ValueError(f"Expected {run.video_packets} video packets, muxed {count} for {run.path}")
