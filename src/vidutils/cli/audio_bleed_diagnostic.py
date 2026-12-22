"""Compare gain-only and muffled-copy models on held-out stereo windows."""

import argparse
from pathlib import Path

import av

from vidutils.audio import audio_bleed_diagnostic


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, nargs="+")
    parser.add_argument("--dominant", choices=("left", "right"), required=True)
    args = parser.parse_args(argv)
    status = 0
    for path in args.video:
        try:
            fit = audio_bleed_diagnostic.compare_bleed_models(audio_bleed_diagnostic.sample_stereo(path), dominant=int(args.dominant == "right"))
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
