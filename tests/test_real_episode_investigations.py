"""Opt-in real-video acceptance tests, one JSON case per recording."""

import asyncio
import json
import os
from pathlib import Path
import sys
from difflib import SequenceMatcher

import pytest


CASES = sorted(Path(__file__).with_name("episode_cases").glob("*.json"))


def title_times(entries, expected_by_language, *, independent_only=False, minimum_similarity=None):
    """Collect actual OCR timestamps per language, never the model's claimed times."""
    from vidutils.episode.episode_investigation_story import tool_result
    from vidutils.episode.episode_title_finder import normalize_title

    times = {language: set() for language in expected_by_language}
    normalized = {language: normalize_title(text) for language, text in expected_by_language.items()}
    minimum_similarity = minimum_similarity or {}
    for event in entries:
        if event["event"] != "mcp.response" or not event["payload"].get("content"):
            continue
        result = tool_result(event["payload"])
        if not isinstance(result, dict) or result.get("simulated") or result.get("language") not in times:
            continue
        language = result["language"]
        for observation in result.get("observations", []):
            if independent_only and observation.get("method", "frame") != "frame":
                continue
            lines = [line["text"] for line in observation["lines"]]
            candidates = [*lines, " ".join(lines)]
            threshold = minimum_similarity.get(language, 1.0)
            if any(SequenceMatcher(None, normalize_title(text), normalized[language], autojunk=False).ratio() >= threshold
                   for text in candidates):
                times[language].add(observation["seconds"])
    return times


def common_title_times(times):
    """Require evidence of every expected language on the same source frames."""
    return set.intersection(*times.values())


def landmark_times(entries, reference):
    from vidutils.episode.episode_investigation_story import tool_result

    matches = set()
    for event in entries:
        if event["event"] == "mcp.response" and event["payload"].get("content"):
            result = tool_result(event["payload"])
            if isinstance(result, dict) and result.get("reference") == Path(reference).name:
                matches.update(hit["seconds"] for hit in result.get("matches", []))
    return matches


def test_bilingual_evidence_requires_coincident_raw_frames():
    def reply(language, seconds, text, method="frame"):
        payload = {"language": language, "observations": [
            {"seconds": seconds, "method": method, "lines": [{"text": text}]}]}
        return {"event": "mcp.response", "payload": {"content": [{"type": "text", "text": json.dumps(payload)}]}}

    expected = {"en": "Slow News Day", "he": "יום חלש בחדשות"}
    entries = [reply("en", 30, "SLOW NEWS DAY"), reply("he", 31, '"יום חלש בחדשות"'),
               reply("he", 30, "יום חלש בחדשות", "temporal")]
    assert common_title_times(title_times(entries, expected)) == {30}
    assert not common_title_times(title_times(entries, expected, independent_only=True))
    entries.append(reply("he", 30, '"יום חלש בחדשות"'))
    assert common_title_times(title_times(entries, expected, independent_only=True)) == {30}


def test_case_specific_raw_ocr_tolerance():
    payload = {"language": "en", "observations": [{"seconds": 10, "method": "frame",
                                                   "lines": [{"text": "CrO88iNG JORdAI"}]}]}
    entries = [{"event": "mcp.response", "payload": {"content": [{"type": "text", "text": json.dumps(payload)}]}}]
    assert not title_times(entries, {"en": "Crossing Jordan"})["en"]
    assert title_times(entries, {"en": "Crossing Jordan"}, independent_only=True,
                       minimum_similarity={"en": .8})["en"] == {10}


async def verify_title(case, video, seconds, log):
    """Independently recheck the actual candidate timestamp through MCP."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from vidutils.episode.episode_agent import Trace
    from vidutils.episode.episode_investigation_story import write_story

    server = "vidutils.cli.episode_mcp"
    verification = case["verification"]
    start, end = verification["search_window"]
    radius = verification["radius"]
    regions = verification.get("regions", [verification])
    parameters = StdioServerParameters(command=sys.executable, args=[
        "-m", server, "--video", str(Path(video).resolve()), "--guide", case["guide"],
        "--season", str(case["season"]), "--extractor", str(Path(os.getenv("VIDUTILS_OCR_EXTRACTOR", "../video-subtitle-extractor")).resolve()),
        "--evidence-dir", str(log.parent / "verification-evidence"),
    ])
    with log.open("x", encoding="utf-8") as stream:
        trace = Trace(stream)
        trace.record("mcp.start", {"command": parameters.command, "args": parameters.args})
        async with stdio_client(parameters) as streams:
            async with ClientSession(*streams) as session:
                trace.record("mcp.request", {"method": "initialize"})
                initialization = await session.initialize()
                trace.record("mcp.response", initialization.model_dump(mode="json", by_alias=True))
                for region in regions:
                    arguments = {"start": max(start, seconds - radius), "end": min(end, seconds + radius),
                                 "interval": verification["interval"], "region": region["region"],
                                 "language": region["language"],
                                 "dark_background_only": region.get("dark_background_only", False),
                                 "single_line": region.get("single_line", False), "temporal": False}
                    trace.record("mcp.request", {"method": "tools/call", "name": "scan_text", "arguments": arguments})
                    result = await session.call_tool("scan_text", arguments)
                    trace.record("mcp.response", result.model_dump(mode="json", by_alias=True, exclude_none=True))
                    assert not result.isError
        trace.record("verification", {"message": "Independent verification of the model's OCR candidate; no LLM was used in this scan."})
    write_story(log, log.with_suffix(".md"))


@pytest.mark.parametrize("case_path", CASES, ids=[path.stem for path in CASES])
def test_real_episode_investigation(case_path, capfd):
    run_live = os.getenv("VIDUTILS_RUN_REAL_EPISODE_TESTS") == "1"
    existing_trace = os.getenv("VIDUTILS_EPISODE_TRACE")
    if not run_live and not existing_trace:
        pytest.skip("Set VIDUTILS_RUN_REAL_EPISODE_TESTS=1 to run real OCR/Ollama, or VIDUTILS_EPISODE_TRACE to check a saved run")

    case = json.loads(case_path.read_text(encoding="utf-8"))
    video = os.getenv("VIDUTILS_EPISODE_VIDEO", case["video"])
    expected = case["expected"]
    verification_settings = case["verification"]

    from vidutils.episode.episode_investigation_story import read_events, tool_result

    if existing_trace:
        log = Path(existing_trace)
    else:
        from vidutils.cli.episode_agent import main

        assert Path(video).is_file(), f"Recording unavailable: {video}"
        arguments = ["--video", video, "--guide", case["guide"], "--season", str(case["season"]),
                     "--extractor", os.getenv("VIDUTILS_OCR_EXTRACTOR", "../video-subtitle-extractor"),
                     "--model", os.getenv("VIDUTILS_EPISODE_MODEL", "qwen3:8b"),
                     "--instructions", case["instructions"]]
        if "landmark" in case:
            arguments += ["--reference", case["landmark"]["reference"]]
        if "closing_landmark" in case:
            arguments += ["--closing-reference", case["closing_landmark"]["reference"]]
        if "max_tool_calls" in case:
            arguments += ["--max-tool-calls", str(case["max_tool_calls"])]
        main(arguments)
        output = capfd.readouterr().out
        log = Path(next(line.removeprefix("Communication log: ") for line in output.splitlines()
                        if line.startswith("Communication log: ")))
        assert log.with_name("story.md").is_file()

    with log.open(encoding="utf-8") as stream:
        events = list(read_events(stream))
    final = next(event["payload"]["answer"] for event in events if event["event"] == "final")
    assert expected["episode_id"].casefold() in final.casefold() and expected["title"].casefold() in final.casefold()
    guides = [tool_result(event["payload"]) for event in events
              if event["event"] == "mcp.response" and event["payload"].get("content")]
    assert any(isinstance(guide, dict) and guide.get("source") == case["guide"]
               and any(episode["id"] == expected["episode_id"] and episode["title"] == expected["title"]
                       for episode in guide.get("episodes", [])) for guide in guides), "No matching episode-guide response in the investigation"
    if "production_code" in expected:
        closing = case["closing_landmark"]
        code = expected["production_code"]
        closing_results = [result for result in guides if isinstance(result, dict)
                           and result.get("reference") == Path(closing["reference"]).name
                           and result.get("video_duration_seconds") is not None]
        assert closing_results, "No closing reference match result"
        assert any(result.get("ignore_y_band") is not None and
                   result["ignore_y_band"] == pytest.approx(closing["ignore_y_band"], abs=1e-5)
                   for result in closing_results), "The closing slate must be matched with the variable band masked"
        anchors = {hit["seconds"] for result in closing_results for hit in result["matches"]
                   if hit["seconds"] >= result["video_duration_seconds"] - closing["tail_seconds"]}
        assert anchors, "The closing slate must be found in the recording tail"
        code_times = title_times(events, {"en": code}, independent_only=True)["en"]
        assert any(abs(seconds - anchor) <= 2 for seconds in code_times for anchor in anchors), \
            "Production code OCR must come from the matched closing slate"
        assert any(isinstance(result, dict) and result.get("code") == code and result.get("approximate")
                   and result.get("tolerance") == expected["production_tolerance"]
                   and any(candidate["id"] == expected["episode_id"] for candidate in result.get("candidates", []))
                   for result in guides), "The model must use the production code as an approximate guide neighborhood"
        assert code.casefold() in final.casefold(), "The final answer must cite the actual production code"
    expected_by_language = expected.get("ocr_text_by_language")
    if expected_by_language is None:
        expected_by_language = {verification_settings["language"]: expected["ocr_text"]}
    if expected.get("require_title_in_answer"):
        from vidutils.episode.episode_title_finder import normalize_title

        normalized_answer = normalize_title(final)
        assert all(normalize_title(text) in normalized_answer for text in expected_by_language.values()), \
            "The model's final answer must cite the actual title OCR text, not unrelated dialogue"
    evidence = title_times(events, expected_by_language)
    for language, times in evidence.items():
        assert times, f"The model's investigation must contain the expected {language} OCR title"
    # The agent may sample the languages on different time grids. Find nearby
    # observations for verification, then require exactly coincident raw frames.
    first_language_times = next(iter(evidence.values()))
    radius = verification_settings["radius"]
    candidates = {seconds for seconds in first_language_times
                  if all(any(abs(seconds - other) <= radius for other in times) for times in evidence.values())}
    assert candidates, "The expected titles were not observed near one another"
    raw_similarity = verification_settings.get("minimum_raw_similarity", {})
    independent = title_times(events, expected_by_language, independent_only=True, minimum_similarity=raw_similarity)
    verification = log.with_name("verification.jsonl")
    if run_live and not verification.exists():
        assert Path(video).is_file(), f"Recording unavailable: {video}"
        asyncio.run(verify_title(case, video, min(candidates), verification))
    if verification.exists():
        with verification.open(encoding="utf-8") as stream:
            verified = title_times(read_events(stream), expected_by_language, independent_only=True,
                                   minimum_similarity=raw_similarity)
        for language in independent:
            independent[language].update(verified[language])
    shared = common_title_times(independent)
    if "landmark" in case:
        landmark = case["landmark"]
        anchors = landmark_times(events, landmark["reference"])
        assert anchors, "The model never established a reference-frame landmark"
        def follows_landmark(seconds):
            return any(0 <= seconds - anchor <= landmark["max_offset_seconds"] for anchor in anchors)

        assert any(follows_landmark(seconds) for seconds in candidates), "The title did not follow a matched landmark"
        shared = {seconds for seconds in shared if follows_landmark(seconds)}
    assert len(shared) >= expected["minimum_independent_frames"], "Insufficient coincident independent raw-frame OCR evidence"
    start, end = verification_settings["search_window"]
    assert all(start <= seconds <= end for seconds in set.union(*evidence.values(), *independent.values()))
