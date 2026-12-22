"""Opt-in regression for a fade-and-production-code natural-language investigation."""

from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from vidutils.episode.episode_investigation_story import read_events, tool_result
from vidutils.episode.episode_title_finder import normalize_title


PROMPT = ('In the first five minutes there is a fade-out to (almost) black. Closely after it, you are supposed '
          'to observe the subtitle on the bottom 3rd of the screen, in Hebrew overlaid on the images, in quotes.\n'
          'There is also a production slate on the last 20 seconds of the entire video with text similar to "5V05". '
          'The "05" is the probable episode number.\nCross reference with Buffy Season 2.')


def test_buffy_fade_investigation():
    existing = os.getenv("VIDUTILS_BUFFY_FADE_TRACE")
    if not existing and os.getenv("VIDUTILS_RUN_REAL_EPISODE_TESTS") != "1":
        pytest.skip("Enable real episode tests or set VIDUTILS_BUFFY_FADE_TRACE to replay an investigation")
    if existing:
        log = Path(existing)
    else:
        video = Path(os.getenv("VIDUTILS_BUFFY_FADE_VIDEO", r"E:\episodes\Buffy\Buffy  3_00 (Cassette Shiri 1303).mkv"))
        assert video.is_file()
        root = Path(__file__).resolve().parent.parent
        output = root / "investigations" / datetime.now().strftime("buffy-fade-%Y-%m-%d_%H-%M-%S-%f")
        subprocess.run([sys.executable, "-m", "vidutils.cli.episode_planned_agent", "--video", str(video),
            "--guide", "https://epguides.com/BuffytheVampireSlayer/", "--season", "2",
            "--extractor", os.getenv("VIDUTILS_OCR_EXTRACTOR", "../video-subtitle-extractor"),
            "--instructions", PROMPT, "--output", str(output), "--model", "qwen3:8b"], check=True)
        log = output / "trace.jsonl"
    with log.open(encoding="utf-8") as stream:
        entries = list(read_events(stream))
    results = [tool_result(event["payload"]) for event in entries if event["event"] == "mcp.response"]
    results = [result for result in results if isinstance(result, dict)]
    plan = next(event["payload"] for event in entries if event["event"] == "plan")
    assert plan["fade"]["start"] == 0 and plan["fade"]["end"] == 300
    assert plan["production"]["tail_seconds"] == 20
    duration = next(result["duration_seconds"] for result in results if "duration_seconds" in result)
    code_hits = [hit for result in results if result.get("tail_seconds") == 20 and result.get("found")
                 for hit in result["matches"] if hit["support_satisfied"]]
    assert any(duration - 20 <= hit["seconds"] <= duration for hit in code_hits)
    transition = next(event["payload"] for event in entries if event["event"] == "selected_transition")
    assert transition["kind"] == "fade_out" and transition["end_luma"] <= 10
    title = normalize_title("נער הלטאה")
    title_reads = [observation for result in results if result.get("language") == "he"
                   for observation in result.get("observations", [])
                   if any(normalize_title(line["text"]) == title for line in observation["lines"])]
    assert any(0 <= observation["seconds"] - transition["seconds"] <= 10 and
               len(observation.get("source_seconds", [])) >= 2 for observation in title_reads)
    final = json.loads(next(event["payload"]["answer"] for event in entries if event["event"] == "final"))
    assert final["episode_id"] == "S02E05" and final["title"] == "Reptile Boy"
    assert normalize_title(final["actual_title_text"]) == title
    assert final["normalized_production_code"].endswith("05")
    assert final["code_neighborhood_supports_title_match"]
    assert (log.parent / "review" / "trace.jsonl").is_file()
