"""Run one bounded video probe and emit JSON observations."""

import argparse
from contextlib import redirect_stdout
from dataclasses import asdict
import json
from pathlib import Path
import sys

import cv2

from vidutils.episode.episode_title_finder import Region, scan_text
from vidutils.core.time_utils import parse_duration
from vidutils.episode.ocr_diagnostics import compare_ocr
from vidutils.episode.search_episode_title import load_engines, load_hebrew_engines
from vidutils.episode.video_probes import FULL_FRAME, composite_glyphs, find_landmark, scan_transitions, track_glyphs


def parse_patch(value):
    try:
        x0, y0, x1, y1 = map(float, value.split(","))
        if 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1:
            return x0, y0, x1, y1
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("Expected a normalized x0,y0,x1,y1 patch")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", choices=("landmark", "transitions", "glyphs", "composite", "ocr"))
    parser.add_argument("video", type=Path)
    parser.add_argument("--window", required=True, nargs=2, type=parse_duration, metavar=("START", "END"))
    parser.add_argument("--patch", type=parse_patch, default=FULL_FRAME)
    parser.add_argument("--interval", type=float)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--min-frames", type=int, default=3, help="Minimum samples per glyph track")
    parser.add_argument("--language", choices=("en", "he"))
    parser.add_argument("--extractor", type=Path)
    parser.add_argument("--output", type=Path, help="New PNG file for the glyph composite")
    parser.add_argument("--compare-ocr", action="store_true",
                        help="Compare original and despeckled Hebrew composites with and without detection")
    parser.add_argument("--max-speck-area", type=int, default=4)
    parser.add_argument("--max-frames", type=int, help="Sample limit for OCR or compositing")
    args = parser.parse_args(argv)
    if args.compare_ocr and (args.probe != "composite" or args.language != "he"):
        parser.error("--compare-ocr requires the composite probe with --language he")
    window = tuple(args.window)
    interval = args.interval if args.interval is not None else {
        "landmark": .2, "transitions": .08, "glyphs": .2, "composite": .2, "ocr": .5,
    }[args.probe]
    report = {"probe": args.probe, "window": window, "patch": args.patch,
              "sample_interval": interval}
    if args.probe == "landmark":
        if args.reference is None:
            parser.error("landmark requires --reference")
        observations = find_landmark(args.video, args.reference, window,
                                     patch=args.patch, interval=interval)
    elif args.probe == "transitions":
        observations = scan_transitions(args.video, window, patch=args.patch, interval=interval)
    elif args.probe == "glyphs":
        observations = track_glyphs(args.video, window, patch=args.patch, interval=interval,
                                    min_frames=args.min_frames)
    elif args.probe == "composite":
        if args.output is None or args.output.suffix.lower() != ".png":
            parser.error("composite requires --output PATH.png")
        if bool(args.language) != bool(args.extractor):
            parser.error("composite OCR requires both --language and --extractor")
        image = composite_glyphs(args.video, window, patch=args.patch, interval=interval,
                                 max_frames=120 if args.max_frames is None else args.max_frames)
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise OSError("Could not encode glyph composite")
        with args.output.open("xb") as stream:
            stream.write(encoded.tobytes())
        report.update(composite=str(args.output), box_space="composite_pixels")
        observations = ()
        if args.compare_ocr:
            with redirect_stdout(sys.stderr):
                detect, recognize = load_hebrew_engines(args.extractor.resolve(), "cpu")
                observations = compare_ocr(image, detect, recognize, max_speck_area=args.max_speck_area)
            report.update(language=args.language, ocr_calls=len(observations))
        elif args.language:
            with redirect_stdout(sys.stderr):
                engines = load_engines(args.extractor.resolve(), {args.language}, "cpu")
                observations = list(engines[args.language](image))
            report.update(language=args.language, ocr_calls=1)
    else:
        if args.extractor is None or args.language is None:
            parser.error("ocr requires --extractor and --language")
        with redirect_stdout(sys.stderr):
            engines = load_engines(args.extractor.resolve(), {args.language}, "cpu")
            observations, frames, calls = scan_text(
                args.video, window, [Region(args.language, args.patch)], engines,
                interval=interval, max_frames=240 if args.max_frames is None else args.max_frames,
            )
        report.update(sampled_frames=frames, ocr_calls=calls)
    report["observations"] = [asdict(item) for item in observations]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
