"""Command-line entry point for episode-planned-agent."""

import sys

from episode_planned_agent import main as run


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
