"""Small, deterministic MCP scenarios for the Episode Finder teaching lesson.

The observations are fixtures, not OCR or decoded video. The tools expose the
same search parameters and evidence structure as the production application.
The real search agent can use this server without video files or OCR models.
"""

import argparse
import asyncio
import json
from math import floor
from pathlib import Path
import sys
from types import SimpleNamespace

from mcp.server.fastmcp import FastMCP

from episode_agent import Trace
from episode_investigation_story import tool_result, write_story
from episode_mcp import slate_code_candidates
from episode_search_agent import search_title_as_agent
from episode_title_finder import compare_text_suggestions as score_suggestions


GUIDE = [{"id": "S03E01", "title": "A New Beginning"},
         {"id": "S03E02", "title": "The Road Home: Part I"},
         {"id": "S03E03", "title": "The Road Home: Part II"}]
BOTTOM = (0, 2 / 3, 1, 1)


def landmark(start, end):
    """Describe an observed fade and the neighboring title-search window."""
    return {"kind": "fade_out", "start": start, "end": end, "start_luma": 70, "end_luma": 6,
            "following_fade_ins": [{"kind": "fade_in", "start": end + 1, "end": end + 2,
                                    "start_luma": 6, "end_luma": 55}],
            "title_search_window": [max(0, start - 5), end + 7]}


def reading(seconds, *lines, mode=None, confidence=.92):
    return {"seconds": seconds, "text_lines": lines, "mode": mode, "confidence": confidence}


SCENARIOS = {
    "direct": {"landmarks": [landmark(100, 101)], "reads": [reading(103, "הדרך הביתה", "חלק א")],
               "search_end": 180, "hint": "Search the first three minutes for a fade."},
    "window_miss": {"landmarks": [landmark(100, 101)], "reads": [reading(103, "הדרך הביתה", "חלק א")],
                    "hint": "Try 03:00–06:00 first. If no fade is returned, try 00:00–03:10 next."},
    "competing_landmarks": {"landmarks": [landmark(90, 91), landmark(210, 211)],
                            "reads": [reading(93, "סדרת הדוגמה"), reading(213, "הדרך הביתה", "חלק א")],
                            "search_end": 300, "hint": "Search the first five minutes. There may be several fade candidates."},
    "ocr_refinement": {"landmarks": [landmark(200, 201)],
                       "reads": [reading(203, "הדרנ הבת", "חי", mode="multiline_temporal", confidence=.42),
                                 reading(203, "הדרך הביתה", "חלק א", mode="multiline_raw")],
                       "hint": "Try 03:00–06:00 first. If OCR is garbled, try independent raw frames."},
    "missing_title": {"landmarks": [landmark(100, 101)], "reads": [], "search_end": 180,
                      "hint": "Search the first three minutes and report unresolved if title evidence is absent."},
}


def make_lesson_server(scenario_name):
    """Create a simulated MCP server with its own independent OCR budget."""
    scenario = SCENARIOS[scenario_name]
    server = FastMCP("Episode Finder lesson simulator")
    remaining_ocr_calls = 240

    @server.tool()
    def get_episode_list() -> dict:
        """Return the fictional lesson episode guide."""
        return {"source": "fictional lesson guide", "episodes": GUIDE, "simulated": True}

    @server.tool()
    def find_transitions(start: float, end: float, kind: str = "fade_out", region: tuple[float, float, float, float] = (0, 0, 1, 1),
                         near_black: bool = True, interval: float = .08, min_duration: float = .4,
                         dark_luma: float = 10) -> dict:
        """Return fixture fade observations inside the requested absolute time window."""
        if not 0 <= start < end <= 480:
            raise ValueError("Invalid fade search window")
        events = [event for event in scenario["landmarks"] if start <= event["start"] and event["end"] <= end]
        return {"requested_window": [start, end], "events": events, "total_matches": len(events),
                "search_passes": [{"interval": interval, "min_duration": min_duration, "dark_luma": dark_luma,
                                   "total_matches": len(events)}], "simulated": True}

    @server.tool()
    def scan_text(start: float, end: float, region: tuple[float, float, float, float], language: str,
                  interval: float = .5, temporal: bool = True, single_line: bool = False, focus_line: bool = False) -> dict:
        """Return simulated OCR observations as explicit text, timestamps and confidence."""
        nonlocal remaining_ocr_calls
        if not 0 <= start < end <= 480 or interval <= 0 or language not in ("en", "he"):
            raise ValueError("Invalid OCR search")
        if remaining_ocr_calls <= 0:
            raise ValueError("OCR budget exhausted")
        mode = "single_line_focused" if focus_line else ("multiline_temporal" if temporal else "multiline_raw")
        sampled = min(remaining_ocr_calls, floor((end - start) / interval) + 1)
        effective_end = min(end, start + (sampled - 1) * interval)
        remaining_ocr_calls -= sampled
        covers_title = region[0] <= BOTTOM[0] and region[1] <= BOTTOM[1] and region[2] >= BOTTOM[2] and region[3] >= BOTTOM[3]
        observations = []
        if covers_title and language == "he":
            for read in scenario["reads"]:
                if start <= read["seconds"] <= effective_end and read["mode"] in (None, mode):
                    observations.append({"seconds": read["seconds"], "language": language,
                        "lines": [{"text": text, "confidence": read["confidence"], "box": [100, 400, 500, 430]}
                                  for text in read["text_lines"]]})
        return {"requested_window": [start, end], "scanned_window": [start, effective_end], "observations": observations,
                "language": language, "sampled_frames": sampled, "ocr_calls": sampled,
                "remaining_frames": remaining_ocr_calls, "remaining_ocr_calls": remaining_ocr_calls, "simulated": True}

    @server.tool()
    def scan_persistent_text(start: float, end: float, region: tuple[float, float, float, float], language: str,
                             interval: float = .2) -> dict:
        """Simulate the focused persistent-text OCR mode without decoding images."""
        return scan_text(start, end, region, language, interval, temporal=True, single_line=True, focus_line=True)

    @server.tool()
    def scan_production_slate() -> dict:
        """Expose observed English code candidates, including a misleading credit fragment."""
        observations = [{"seconds": 470, "lines": [{"text": text, "confidence": confidence, "box": [20, 20, 100, 40]}
                         for text, confidence in [("Copyright 2000", .95), ("3FX02", .94), ("All Rights Reserved", .95)]]},
                        {"seconds": 466, "lines": [{"text": "Hi1", "confidence": .42, "box": [20, 20, 50, 40]}]}]
        return {"language": "en", "tail_seconds": 20, "observations": observations,
                "code_candidates": slate_code_candidates(observations), "simulated": True}

    @server.tool()
    def compare_text_suggestions(suggestions: list[str], observations: dict[str, list[str]]) -> dict:
        """Reuse the production deterministic fuzzy-matching implementation."""
        return score_suggestions(suggestions, observations)

    return server


async def call_lesson_tool(server, name, arguments):
    """Invoke the actual FastMCP tool and unwrap its structured result."""
    response = await server.call_tool(name, arguments)
    blocks = response[0] if isinstance(response, tuple) else response
    return tool_result({"content": [block.model_dump(mode="json") for block in blocks]})


async def run_lesson(args):
    """Run the real search controller against the simulated MCP server and local Qwen."""
    server = make_lesson_server(args.scenario)
    args.output.mkdir(parents=True, exist_ok=True)
    log = args.output / "trace.jsonl"
    scenario = SCENARIOS[args.scenario]
    description = ("Find the Hebrew episode title near a fade. " + scenario["hint"]
                   + " The title may have two lines in the bottom third. Ignore the series logo and dialogue.")
    settings = SimpleNamespace(model=args.model, url=args.url, instructions=description)
    try:
        with log.open("x", encoding="utf-8") as stream:
            trace = Trace(stream)
            trace.record("mcp.start", {"args": ["--demo"], "scenario": args.scenario})

            async def call(name, arguments):
                trace.record("mcp.request", {"method": "tools/call", "name": name, "arguments": arguments})
                result = await call_lesson_tool(server, name, arguments)
                trace.record("mcp.response", {"structuredContent": result})
                return result

            try:
                await search_title_as_agent(settings, trace, call, {"start": 0, "end": scenario.get("search_end", 480), "region": [0, 0, 1, 1]},
                                             {"language": "he", "region": list(BOTTOM)})
                trace.record("final", {"answer": "Simulated title search completed; evidence is ready for episode review."})
            except ValueError as exc:
                trace.record("final", {"answer": f"Unresolved simulated search: {exc}"})
    finally:
        write_story(log, args.output / "story.md")
    print(f"Investigation story: {args.output / 'story.md'}")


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


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
