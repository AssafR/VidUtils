"""Exploratory field cadence traces for consecutively decoded clips."""

import argparse
from pathlib import Path

import cv2

from vidutils.crop.crop_video import stratified_frame_indices
from vidutils.vhs import pal_cadence_probe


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
        frames = list(pal_cadence_probe.synthetic_frames(pattern))
        for i, frame in enumerate(frames):
            if not cv2.imwrite(str(directory / f"{i:03}.png"), frame):
                raise OSError(f"Cannot write control {name}, frame {i}")
        pal_cadence_probe.write_trace(args.output / f"{name}.csv", pal_cadence_probe.measure_field_window(frames))

    if not args.full_scan:
        fps, windows = pal_cadence_probe.sample_luma_windows(args.clip, count=args.windows,
                                           length=args.window_frames, seed=args.seed)
        for crop in sorted({0, args.bottom_crop}):
            pal_cadence_probe.write_trace(args.output / f"clip-crop-{crop}.csv",
                        pal_cadence_probe.measure_sampled_windows(windows, fps=fps, bottom_crop=crop))
        count = sum(len(frames) for _, frames in windows)
        print(f"Sampled {count} decoded frames in {len(windows)} windows "
              f"({fps:g} nominal fps). Start frames: {[start for start, _ in windows]}")
        return

    for crop in sorted({0, args.bottom_crop}):
        with pal_cadence_probe.decode_luma(args.clip) as (fps, frames):
            count = 0

            def timed_rows():
                nonlocal count
                for row in pal_cadence_probe.measure_field_window(frames, bottom_crop=crop):
                    count += 1
                    if fps > 0:
                        row["nominal_seconds"] = row["frame"] / fps
                    if count % 5000 == 0:
                        print(f"Crop {crop}: {count} frames", flush=True)
                    yield row

            pal_cadence_probe.write_trace(args.output / f"clip-crop-{crop}.csv", timed_rows())
            if not count:
                raise ValueError(f"No decoded frames in {args.clip}")
            print(f"Crop {crop}: {count} decoded frames, {fps:g} nominal fps", flush=True)
    print("Stratified review anchors:", stratified_frame_indices(count, min(5, count)))


if __name__ == "__main__":
    raise SystemExit(main())
