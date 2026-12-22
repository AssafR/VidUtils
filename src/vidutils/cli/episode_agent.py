"""Investigate an episode with a local Ollama model and an MCP subprocess."""

import argparse
import asyncio
import sys
from datetime import datetime
from pathlib import Path

from vidutils.episode import episode_agent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Use explicit simulated OCR and guide data")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--guide", help="Local JSON file or epguides show URL")
    parser.add_argument("--season", type=int, help="Limit the episode guide to this season")
    parser.add_argument("--refresh-guide", action="store_true", help="Refresh the cached epguides page")
    parser.add_argument("--extractor", type=Path)
    parser.add_argument("--reference", type=Path, help="Optional reference frame for landmark matching")
    parser.add_argument("--closing-reference", type=Path, help="Optional reference frame for tail landmark matching")
    parser.add_argument("--device", choices=("cpu", "gpu:0"), default="cpu")
    parser.add_argument("--instructions")
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--think", action=argparse.BooleanOptionalAction, default=False,
                        help="Enable model reasoning with a larger response budget")
    parser.add_argument("--url", default="http://localhost:11434")
    parser.add_argument("--max-tool-calls", type=int, default=12)
    parser.add_argument("--log", type=Path, help="Override the default investigation log path")
    parser.add_argument("--save-evidence", action=argparse.BooleanOptionalAction, default=True,
                        help="Save OCR input images (default: enabled)")
    args = parser.parse_args(argv)
    if not args.demo and not all((args.video, args.guide, args.extractor, args.instructions)):
        parser.error("provide --video, --guide, --extractor and --instructions, or --demo")
    if args.max_tool_calls < 1:
        parser.error("--max-tool-calls must be positive")
    if args.season is not None and args.season < 1:
        parser.error("--season must be positive")
    if args.log is None:
        folder = episode_agent.INVESTIGATIONS_DIR / datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
        folder.mkdir(parents=True)
        args.log = folder / "trace.jsonl"
        story_path = folder / "story.md"
        evidence_dir = folder / "evidence"
    else:
        story_path = args.log.with_suffix(".md")
        if story_path == args.log:
            story_path = args.log.with_name(args.log.name + ".story.md")
        evidence_dir = args.log.parent / (args.log.stem + "-evidence")
    args.evidence_dir = evidence_dir if args.save_evidence and not args.demo else None
    stream = args.log.open("x", encoding="utf-8")
    try:
        with stream:
            trace = episode_agent.Trace(stream)
            print(f"Communication log: {args.log.resolve()}", flush=True)
            try:
                print(asyncio.run(episode_agent.run(args, trace)))
            except (Exception, KeyboardInterrupt) as exc:
                trace.record("error", {"type": type(exc).__name__, "message": str(exc)})
                raise
    finally:
        try:
            episode_agent.write_story(args.log, story_path)
            print(f"Investigation story: {story_path.resolve()}", flush=True)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"Could not write investigation story: {exc}", file=sys.stderr)


def console_main():
    sys.stdout.reconfigure(encoding="utf-8")
    return main()


if __name__ == "__main__":
    raise SystemExit(console_main())
