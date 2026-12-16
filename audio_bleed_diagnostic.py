"""Compare gain-only and muffled-copy models on held-out stereo windows."""

import argparse
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from scipy.optimize import nnls
from scipy.signal import butter, sosfiltfilt

from audio_channel_analysis import _lag_correlations, read_stereo_window


CUTOFFS = (800, 2000, 4500, 9000)


@dataclass(frozen=True)
class BleedFit:
    train_windows: int
    held_out_windows: int
    gain_only_error: float
    muffled_error: float
    muffled_error_vs_dominant: float
    improved_windows: int
    coefficients: tuple[float, ...]
    cutoffs: tuple[int, ...]


def _features(signal, rate, cutoffs):
    return np.column_stack([signal, *(
        sosfiltfilt(butter(2, cutoff, fs=rate, output="sos"), signal)
        for cutoff in cutoffs
    )])


def compare_bleed_models(windows, *, dominant: int) -> BleedFit:
    """Fit alternating windows and report residuals on the unused windows.

    Windows are (sample rate, channel-first samples) pairs. Both models
    use the same per-window timing estimate, with gains fit on training only.
    """
    aligned = []
    for rate, stereo in windows:
        stereo = stereo.astype(np.float64)
        stereo -= stereo.mean(axis=1, keepdims=True)
        loud, quiet = stereo[dominant], stereo[1 - dominant]
        loud_rms = np.sqrt(np.mean(loud ** 2))
        if loud_rms < .01 or np.sqrt(np.mean(quiet ** 2)) < .0005:
            continue
        timing = _lag_correlations([stereo], rate)
        if timing is None:
            continue
        correlation, limit = timing
        lag = int(correlation.argmax()) - limit
        lag = lag if dominant == 0 else -lag
        if abs(lag) == limit:
            continue
        stop = len(loud) - limit
        aligned.append((rate, loud[limit:stop] / loud_rms,
                        quiet[limit + lag:stop + lag] / loud_rms))
    train, held_out = aligned[::2], aligned[1::2]
    if len(train) < 2 or len(held_out) < 2:
        raise ValueError("Need at least four usable stereo windows for a train/test comparison.")
    cutoffs = tuple(f for f in CUTOFFS if f < min(row[0] for row in aligned) * .45)

    def design(rows):
        return (np.vstack([_features(x, rate, cutoffs) for rate, x, _ in rows]),
                np.concatenate([y for _, _, y in rows]))

    x, y = design(train)
    gain = max(0., float(x[:, 0] @ y / (x[:, 0] @ x[:, 0])))
    gains, _ = nnls(x, y)
    baseline_error, filtered_error, dominant_error = [], [], []
    for rate, loud, quiet in held_out:
        fitted = _features(loud, rate, cutoffs) @ gains
        quiet_norm = np.linalg.norm(quiet)
        baseline_error.append(np.linalg.norm(quiet - gain * loud) / quiet_norm)
        filtered_error.append(np.linalg.norm(quiet - fitted) / quiet_norm)
        dominant_error.append(np.linalg.norm(quiet - fitted) / np.linalg.norm(loud))
    return BleedFit(len(train), len(held_out), float(np.median(baseline_error)),
                    float(np.median(filtered_error)), float(np.median(dominant_error)),
                    sum(a > b for a, b in zip(baseline_error, filtered_error)),
                    tuple(map(float, gains)), cutoffs)


def sample_stereo(path, count=16):
    """Read the same deterministic, evenly spaced short windows on each run."""
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError("No audio stream found.")
        stream = container.streams.audio[0]
        if stream.codec_context.channels != 2:
            raise ValueError("The first audio stream must have two channels.")
        duration = (stream.duration * stream.time_base if stream.duration and stream.time_base
                    else Fraction(container.duration or 0, av.time_base))
        if duration <= 0:
            raise ValueError("Audio duration is unavailable.")
        interval = duration / count
        length = min(Fraction(3, 2), interval)
        windows = []
        for index in range(count):
            try:
                blocks, rate = read_stereo_window(
                    container, stream, index * interval + (interval - length) / 2, length)
            except av.FFmpegError:
                continue
            if blocks:
                windows.append((rate, np.concatenate(blocks, axis=1)))
        return windows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, nargs="+")
    parser.add_argument("--dominant", choices=("left", "right"), required=True)
    args = parser.parse_args(argv)
    status = 0
    for path in args.video:
        try:
            fit = compare_bleed_models(sample_stereo(path), dominant=int(args.dominant == "right"))
        except (ValueError, OSError, av.FFmpegError) as exc:
            print(f"{path.name}: {exc}")
            status = 2
            continue
        print(f"{path.name}: {fit.train_windows} training, {fit.held_out_windows} held out", flush=True)
        print(f"  Median residual (% of quieter channel RMS): "
              f"gain only {fit.gain_only_error:.1%}, muffling model {fit.muffled_error:.1%}")
        print(f"  Muffling model residual: {fit.muffled_error_vs_dominant:.1%} of louder RMS; "
              f"improved {fit.improved_windows}/{fit.held_out_windows} held-out windows")
        print(f"  Weights for dry + low-pass {fit.cutoffs}: "
              f"{tuple(round(value, 4) for value in fit.coefficients)}", flush=True)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
