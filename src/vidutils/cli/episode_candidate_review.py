"""Review a logged two-signal episode investigation using a local Ollama model."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from vidutils.episode import episode_candidate_review


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--language", required=True, choices=("he", "en"))
    parser.add_argument("--instructions", required=True)
    parser.add_argument("--focus-seconds", type=float, default=20)
    parser.add_argument("--tolerance", type=int, default=2)
    parser.add_argument("--season-override", type=int, help="Use this season when the production-code prefix does not encode it")
    parser.add_argument("--allow-tail-ocr", action="store_true", help="Allow actual code OCR within a recorded closing search window when the slate match failed")
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--url", default="http://localhost:11434")
    args = parser.parse_args()
    if not 0 < args.focus_seconds <= 120 or not 0 <= args.tolerance <= 10:
        parser.error("Use a positive focus of at most 120 seconds and a tolerance of 0–10")
    print(json.dumps(asyncio.run(episode_candidate_review.review(args)), ensure_ascii=False, indent=2))


def console_main():
    sys.stdout.reconfigure(encoding="utf-8")
    return main()


if __name__ == "__main__":
    raise SystemExit(console_main())
