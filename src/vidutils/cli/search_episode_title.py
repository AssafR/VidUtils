"""Run the episode-title search with local models from Video Subtitle Extractor."""

import argparse
import json
import sys
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path

from vidutils.core.time_utils import parse_duration
from vidutils.episode import search_episode_title
from vidutils.episode.episode_title_finder import Alias, Episode, Region, save_evidence


def region_arg(value):
    try:
        language, coords = value.split(":", 1)
        x0, y0, x1, y1 = map(float, coords.split(","))
        if language not in ("en", "he") or not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use en:x0,y0,x1,y1 or he:x0,y0,x1,y1 in normalized coordinates") from exc
    return Region(language, (x0, y0, x1, y1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("catalog", type=Path, help="JSON list of episode IDs, titles, and optional aliases")
    parser.add_argument("--extractor", required=True, type=Path)
    parser.add_argument("--window", required=True, nargs=2, type=parse_duration, metavar=("START", "END"))
    parser.add_argument("--region", required=True, action="append", type=region_arg)
    parser.add_argument("--interval", type=float, default=.5)
    parser.add_argument("--max-frames", type=int, default=240)
    parser.add_argument("--device", choices=("cpu", "gpu:0"), default="cpu")
    parser.add_argument("--evidence", type=Path, help="Save the strongest matched frame as a new PNG")
    args = parser.parse_args(argv)
    entries = json.loads(args.catalog.read_text(encoding="utf-8-sig"))
    catalog = [Episode(entry["id"], entry["title"],
                       tuple(Alias(**alias) for alias in entry.get("aliases", ())))
               for entry in entries]
    with redirect_stdout(sys.stderr):
        engines = search_episode_title.load_engines(args.extractor.resolve(), {region.language for region in args.region},
                               args.device)
        result = search_episode_title.find_episode_title(args.video, tuple(args.window), args.region, catalog, engines,
                                    interval=args.interval, max_frames=args.max_frames)
    if args.evidence and result.episode:
        save_evidence(args.video, result.candidates[0].strongest, args.evidence)
    print(json.dumps(asdict(result), ensure_ascii=True, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
