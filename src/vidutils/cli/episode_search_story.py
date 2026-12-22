"""Turn episode title search JSON into a human-readable evidence report."""

import argparse
import json
import sys
from pathlib import Path

from vidutils.episode import episode_search_story


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_file", nargs="?", type=Path, help="Search result JSON; defaults to stdin")
    parser.add_argument("--candidates", type=int, default=3)
    parser.add_argument("--other-observations", type=int, default=6)
    args = parser.parse_args(argv)
    try:
        raw = args.json_file.read_text(encoding="utf-8-sig") if args.json_file else sys.stdin.read()
        report = episode_search_story.render_story(json.loads(raw.lstrip("\ufeff")), candidate_limit=args.candidates,
                              other_limit=args.other_observations)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Could not render search result: {exc}")
    print(report)


def console_main():
    sys.stdout.reconfigure(encoding="utf-8")
    return main()


if __name__ == "__main__":
    raise SystemExit(console_main())
