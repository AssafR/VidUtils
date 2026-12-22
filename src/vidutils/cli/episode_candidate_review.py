"""Command-line entry point for episode-candidate-review."""

import sys

from episode_candidate_review import main as run


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
