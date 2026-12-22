"""Run a fade-and-production-code investigation planned by a local Ollama model."""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from vidutils.episode import episode_planned_agent
from vidutils.episode.episode_agent import Trace
from vidutils.episode.episode_candidate_review import review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--guide", required=True)
    parser.add_argument("--season", required=True, type=int)
    parser.add_argument("--extractor", required=True, type=Path)
    parser.add_argument("--instructions", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--discover-production", action="store_true", help="Discover the code format from actual slate OCR and compare several fade candidates")
    parser.add_argument("--url", default="http://localhost:11434")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    log = args.output / "trace.jsonl"
    print(f"Communication log: {log.resolve()}", flush=True)
    try:
        plan = asyncio.run(episode_planned_agent.acquire(args, log))
        settings = SimpleNamespace(trace=log, output=args.output / "review", language=plan["title"]["language"],
            instructions=args.instructions, focus_seconds=plan["title"]["after_seconds"], tolerance=2,
            model=args.model, url=args.url, allow_tail_ocr=True,
            season_override=plan["selected_code"]["season_override"] if args.discover_production else args.season,
            compare_all_landmarks=args.discover_production)
        answer = asyncio.run(review(settings))
        print(json.dumps(answer, ensure_ascii=False, indent=2))
        with log.open("a", encoding="utf-8") as stream:
            Trace(stream).record("final", {"answer": json.dumps(answer, ensure_ascii=False), "tool_calls": None})
    except Exception as exc:
        if log.is_file():
            with log.open("a", encoding="utf-8") as stream:
                Trace(stream).record("error", {"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        if log.is_file():
            episode_planned_agent.write_story(log, args.output / "story.md")


def console_main():
    sys.stdout.reconfigure(encoding="utf-8")
    return main()


if __name__ == "__main__":
    raise SystemExit(console_main())
