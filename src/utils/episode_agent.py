"""Compatibility launcher for episode_agent."""

from vidutils.cli.episode_agent import console_main as main


if __name__ == "__main__":
    raise SystemExit(main())
