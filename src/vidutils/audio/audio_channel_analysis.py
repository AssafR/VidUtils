"""Classify the first audio stream for customer delivery."""

from dataclasses import dataclass
from fractions import Fraction

import av
import numpy as np


@dataclass(frozen=True)
class AudioAnalysis:
    codec: str | None
    channels: int | None
    result: str
    checked_windows: int = 0
    peak_difference: float | None = None
    delay_samples: int | None = None
    sample_rate: int | None = None
    aligned_correlation: float | None = None
    active_channel: int | None = None
    bleed_support: int = 0
    bleed_compatible: int = 0
    dominant_windows: int = 0

    @property
    def action(self) -> str:
        if self.result == "absent":
            return "none"
        if self.result == "mono":
            return "mono"
        if self.result == "near_mono":
            return "mono_left"
        if self.result in ("one_active_channel", "mono_with_bleed"):
            return "mono_right" if self.active_channel == 1 else "mono_left"
        return "copy" if self.codec == "aac" else "aac"


def stereo_difference(samples: np.ndarray, *, channel_rms: np.ndarray | None = None) -> float | None:
    """Measure L-R RMS on audible samples, optionally matching window levels."""
    power = float(np.mean(samples ** 2))
    if power < .01 ** 2:
        return None
    if channel_rms is not None and np.all(channel_rms >= .01):
        samples = samples / channel_rms[:, None]
        power = float(np.mean(samples ** 2))
    return float(np.sqrt(np.mean((samples[0] - samples[1]) ** 2) / power))


def _samples(frame):
    data = frame.to_ndarray()
    if not frame.format.is_planar:
        data = data.reshape(-1, 2).T
    if np.issubdtype(data.dtype, np.unsignedinteger):
        midpoint = (np.iinfo(data.dtype).max + 1) / 2
        return (data.astype(np.float32) - midpoint) / midpoint
    if np.issubdtype(data.dtype, np.signedinteger):
        return data.astype(np.float32) / -float(np.iinfo(data.dtype).min)
    return data.astype(np.float32, copy=False)


def _lag_correlations(blocks, rate):
    """Estimate correlations for shifts within one millisecond."""
    samples = np.concatenate(blocks, axis=1).astype(np.float64)
    samples -= samples.mean(axis=1, keepdims=True)
    left, right = samples
    limit = max(1, rate // 1000)
    if len(left) <= 2 * limit + 1:
        return None
    reference = left[limit:-limit]
    length = len(reference)
    right_power = np.concatenate(([0.], np.cumsum(right ** 2)))
    norms = np.sqrt(np.sum(reference ** 2) * (right_power[length:] - right_power[:-length]))
    fft_size = 1 << (len(right) - 1).bit_length()
    cross = np.fft.rfft(right, fft_size) * np.fft.rfft(reference, fft_size).conj()
    # The valid lags use only overlapping samples, so none wrap around.
    correlation = np.fft.irfft(cross, fft_size)[:len(norms)] / np.maximum(norms, 1e-12)
    return correlation, limit


def _timing_evidence(correlation, limit, rate):
    """Find a clear, positively correlated timing peak."""
    peak = int(correlation.argmax())
    score = min(1., float(correlation[peak]))
    alternatives = np.delete(correlation, slice(max(0, peak - 2), peak + 3))
    if (peak in (0, len(correlation) - 1) or peak == limit or score < .99
            or score - correlation[limit] < .003
            or (alternatives.size and score - alternatives.max() < .003)):
        return 0, rate, score
    return peak - limit, rate, score


def read_stereo_window(container, stream, start, length):
    """Decode a time window as channel-first floating-point audio blocks."""
    time_base = stream.time_base
    if time_base is None:
        return [], None
    origin = (stream.start_time or 0) * time_base
    target = origin + start
    # Matroska usually indexes the video. Older splits can also lack every
    # audio key flag, making audio-only seeking fail even with valid samples.
    if container.streams.video:
        container.seek(int(target * av.time_base), backward=True)
    else:
        container.seek(int(target / time_base), stream=stream, backward=True)
    blocks = []
    sample_rate = None
    for index, frame in enumerate(container.decode(stream)):
        if index >= 1024:
            break
        if frame.pts is None or frame.time_base is None:
            continue
        at = frame.pts * frame.time_base
        rate = frame.sample_rate
        if not rate or len(frame.layout.channels) != 2:
            continue
        if at >= target + length:
            break
        first = max(0, int((target - at) * rate))
        last = min(frame.samples, int((target + length - at) * rate))
        if first >= last:
            continue
        if sample_rate is not None and rate != sample_rate:
            return [], None
        sample_rate = rate
        blocks.append(_samples(frame)[:, first:last])
    return blocks, sample_rate


def _window_difference(container, stream, start, length):
    blocks, rate = read_stereo_window(container, stream, start, length)
    if not blocks:
        return None, None, None, None, False, None
    # Fit one positive gain per channel for the entire window, so changing
    # channel balance within the window remains visible in the residual.
    power = sum(np.sum(block ** 2, axis=1, dtype=np.float64) for block in blocks)
    rms = np.sqrt(power / sum(block.shape[1] for block in blocks))
    peak_levels = np.maximum.reduce([np.max(abs(block), axis=1) for block in blocks])
    active = int(rms.argmax())
    quiet = 1 - active
    # Guard against a weak but distinct channel or a brief isolated sound.
    single = (active if rms[quiet] <= .001 and rms[quiet] <= .0316 * rms[active]
              and peak_levels[quiet] <= .005 else None)
    differences = []
    for block in blocks:
        difference = stereo_difference(block, channel_rms=rms)
        if difference is not None and np.isfinite(difference):
            differences.append(difference)
    # A single loud click should not decide whether an entire window is mono.
    if not differences:
        return None, None, None, None, False, None
    timing = bleed = None
    level_ratio = rms[quiet] / rms[active] if rms[active] else 1
    can_check_timing = rms[quiet] >= .01
    dominates = level_ratio <= 10 ** (-15 / 20)
    conflicting_audio = rms[quiet] >= .01 and not dominates
    can_check_bleed = single is None and .001 < rms[quiet] and dominates
    if dominates and rms[active] < .01 and rms[quiet] <= .001 and peak_levels[quiet] <= .005:
        bleed = active, None, False
    if can_check_timing or can_check_bleed:
        lag_result = _lag_correlations(blocks, rate)
        if lag_result is not None:
            correlation, limit = lag_result
            if can_check_timing:
                timing = _timing_evidence(correlation, limit, rate)
            if can_check_bleed:
                peak = int(correlation.argmax())
                score = min(1., float(correlation[peak]))
                if rms[quiet] >= .01 and score < .65:
                    conflicting_audio = True
                if 0 < peak < len(correlation) - 1 and score >= .80:
                    # Orthogonal residual after fitting the quieter channel
                    # to the louder one, relative to the louder channel RMS.
                    residual = level_ratio * np.sqrt(1 - score ** 2)
                    if residual <= .08:
                        bleed = active, score, score >= .85
    return (float(np.percentile(differences, 90)), timing, single, bleed,
            conflicting_audio, (active, dominates))


def _bleed_consensus(votes, conflicting_audio, *, channel_levels=()):
    strong = [vote for vote in votes if vote is not None and vote[2]]
    if conflicting_audio or len(strong) < 5:
        return None
    dominant = strong[0][0]
    if any(vote is not None and vote[0] != dominant for vote in votes):
        return None
    compatible = sum(vote is not None and vote[1] is not None for vote in votes)
    strong_majority = len(strong) * 3 >= len(votes) * 2
    consistent_copy = compatible * 10 >= len(votes) * 9 and len(strong) * 5 >= len(votes) * 2
    dominant_copy = (
        len(channel_levels) >= 12
        and all(channel == dominant for channel, _ in channel_levels)
        and sum(dominates for _, dominates in channel_levels) * 10 >= len(channel_levels) * 9
        and len(strong) * 5 >= len(votes) * 2
    )
    if not (strong_majority or consistent_copy or dominant_copy):
        return None
    return dominant, len(strong), min(vote[1] for vote in strong), compatible


def analyze_audio(path, *, progress=None) -> AudioAnalysis:
    """Inspect stereo windows across the file, including edges before dropping a channel."""
    codec = None
    channels = None
    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                return AudioAnalysis(None, None, "absent")
            stream = container.streams.audio[0]
            codec = stream.codec_context.name
            channels = stream.codec_context.channels or None
            if channels == 1:
                return AudioAnalysis(codec, channels, "mono")
            if channels != 2:
                return AudioAnalysis(codec, channels, "separate" if channels else "inconclusive")
            if stream.duration and stream.time_base:
                duration = stream.duration * stream.time_base
            elif container.duration:
                duration = Fraction(container.duration, av.time_base)
            else:
                return AudioAnalysis(codec, channels, "inconclusive")
            if duration <= 0:
                return AudioAnalysis(codec, channels, "inconclusive")
            count = min(8, max(1, int(duration)))
            segment = duration / count
            length = min(Fraction(3, 2), segment)
            max_windows = count * 4
            differences = []
            timing = []
            active_channels = []
            bleed_windows = []
            channel_levels = []
            fallback_used = False
            conflicting_audio = False

            def read_window(start):
                nonlocal conflicting_audio
                try:
                    difference, timing_result, active_channel, bleed, conflict, levels = _window_difference(
                        container, stream, start, length)
                except av.FFmpegError:
                    return
                if difference is not None:
                    differences.append(difference)
                    active_channels.append(active_channel)
                    bleed_windows.append(bleed)
                    channel_levels.append(levels)
                if timing_result is not None:
                    timing.append(timing_result)
                conflicting_audio = conflicting_audio or conflict

            for slot in range(count):
                read_window(slot * segment + (segment - length) / 2)
                if progress is not None:
                    progress(slot + 1, max_windows)
            # Long captures can change active sides before the first midpoint
            # sample. Check both ends before discarding a seemingly silent side.
            if (segment > length and len(active_channels) >= 3 and active_channels[0] is not None
                    and all(channel == active_channels[0] for channel in active_channels)):
                read_window(Fraction(0))
                read_window(duration - length)
            positive = sum(vote is not None and vote[2] for vote in bleed_windows)
            if (0 < positive < len(bleed_windows) and not conflicting_audio
                    and segment >= 4 * length):
                for slot in range(count):
                    offset = segment / 4 if slot % 2 == 0 else 3 * segment / 4
                    read_window(slot * segment + offset - length / 2)
                    if progress is not None:
                        progress(count + slot + 1, max_windows)
                if _bleed_consensus(bleed_windows, conflicting_audio) is None and not conflicting_audio:
                    fallback_used = True
                    offset_pairs = [(Fraction(3, 4), Fraction(1, 4))]
                    if segment >= 8 * length:
                        offset_pairs.append((Fraction(1, 8), Fraction(7, 8)))
                    for round_index, offsets in enumerate(offset_pairs, 2):
                        for slot in range(count):
                            read_window((slot + offsets[slot % 2]) * segment - length / 2)
                            if progress is not None:
                                progress(round_index * count + slot + 1, max_windows)
            if progress is not None:
                progress(max_windows, max_windows)
    except (OSError, av.FFmpegError):
        return AudioAnalysis(codec, channels, "inconclusive")
    peak = max(differences, default=None)
    if peak is not None and peak > .08:
        if len(active_channels) >= 3 and active_channels[0] is not None and all(
            value == active_channels[0] for value in active_channels
        ):
            return AudioAnalysis(codec, channels, "one_active_channel", len(differences), peak,
                                 active_channel=active_channels[0])
        if len(timing) >= 3:
            delay, rate, _ = timing[0]
            if delay and all(other_delay == delay and other_rate == rate
                             for other_delay, other_rate, _ in timing):
                return AudioAnalysis(codec, channels, "near_mono", len(differences), peak,
                                     delay, rate, min(score for _, _, score in timing))
        bleed_result = _bleed_consensus(bleed_windows, conflicting_audio)
        dominant_windows = 0
        if bleed_result is None and fallback_used:
            bleed_result = _bleed_consensus(bleed_windows, conflicting_audio,
                                            channel_levels=channel_levels)
            if bleed_result is not None:
                dominant_windows = sum(bool(dominates) for _, dominates in channel_levels)
        if bleed_result is not None:
            dominant, support, score, compatible = bleed_result
            return AudioAnalysis(codec, channels, "mono_with_bleed", len(differences), peak,
                                 aligned_correlation=score, active_channel=dominant,
                                 bleed_support=support, bleed_compatible=compatible,
                                 dominant_windows=dominant_windows)
        result = "separate"
    elif len(differences) >= min(3, count):
        result = "mono"
    else:
        result = "inconclusive"
    return AudioAnalysis(codec, channels, result, len(differences), peak)
