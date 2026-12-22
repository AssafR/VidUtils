"""Command-line entry point for episode-investigation-story."""

import sys

from episode_investigation_story import main as run


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
