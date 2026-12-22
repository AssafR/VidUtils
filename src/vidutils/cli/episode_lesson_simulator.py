"""Command-line entry point for episode-lesson-simulator."""

import sys

from episode_lesson_simulator import main as run


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
