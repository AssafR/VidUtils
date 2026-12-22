"""Turn an Episode Finder JSON Lines investigation log into a readable story."""

import argparse
import sys
from pathlib import Path

from vidutils.episode import episode_investigation_story


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", type=Path, help="JSONL investigation log (defaults to stdin)")
    parser.add_argument("--output", type=Path, help="Write a new Markdown report instead of printing it")
    args = parser.parse_args(argv)
    try:
        if args.log and args.output:
            episode_investigation_story.write_story(args.log, args.output)
            return
        if args.log:
            with args.log.open(encoding="utf-8-sig") as stream:
                story = episode_investigation_story.render_story(episode_investigation_story.read_events(stream))
        else:
            story = episode_investigation_story.render_story(episode_investigation_story.read_events(sys.stdin))
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                print(story, file=stream)
        else:
            print(story)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Could not render investigation log: {exc}")


def console_main():
    sys.stdout.reconfigure(encoding="utf-8")
    return main()


if __name__ == "__main__":
    raise SystemExit(console_main())
