"""Small, deterministic MCP scenarios for the Episode Finder teaching lesson.

The observations are fixtures, not OCR or decoded video. The tools expose the
same search parameters and evidence structure as the production application.
The real search agent can use this server without video files or OCR models.
"""

import argparse
import asyncio
import sys
from pathlib import Path

from vidutils.episode.episode_lesson_simulator import run_lesson
from vidutils.mcp.tools.lesson import SCENARIOS, make_lesson_server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--url", default="http://localhost:11434")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stdio", action="store_true", help="Host only the simulated MCP server over stdio")
    args = parser.parse_args()
    if args.stdio:
        make_lesson_server(args.scenario).run(transport="stdio")
    elif args.output is None:
        parser.error("Provide --output for an investigation or --stdio for the MCP server")
    else:
        asyncio.run(run_lesson(args))


def console_main():
    sys.stdout.reconfigure(encoding="utf-8")
    return main()


if __name__ == "__main__":
    raise SystemExit(console_main())
