"""Exercise the real MCP transport with a deterministic stand-in for Ollama."""

from vidutils.cli import episode_agent as episode_agent_cli

import asyncio
import io
import json
from pathlib import Path
import sys

import pytest

pytest.importorskip("mcp")
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from vidutils.episode.episode_agent import Trace, investigate
import vidutils.episode.episode_agent as episode_agent
import vidutils.episode.episode_mcp as episode_mcp
from vidutils.episode.episode_investigation_story import read_events, render_story


SERVER = "vidutils.cli.episode_mcp"


def tool_call(name, **arguments):
    return {"message": {"role": "assistant", "content": "", "tool_calls": [
        {"function": {"name": name, "arguments": arguments}}]}}


def test_investigation_and_trace():
    log = io.StringIO()
    replies = iter([
        tool_call("get_episode_list"),
        tool_call("scan_text", start=60, end=89, interval=1, region=[0, .3, 1, .7], language="en"),
        tool_call("scan_text", start=90, end=95, interval=1, region=[0, .3, 1, .7], language="en"),
        {"message": {"role": "assistant", "content": "Matched S01E02 — Second Wind at 90 and 91 seconds."}},
    ])
    requests = []

    def chat(request):
        requests.append(json.loads(json.dumps(request)))
        return next(replies)

    async def exercise():
        async with stdio_client(StdioServerParameters(command=sys.executable, args=["-m", SERVER, "--demo"])) as streams:
            async with ClientSession(*streams) as session:
                await session.initialize()
                answer = await investigate(session, chat, "fake-model", "Find the title", Trace(log))
                assert "S01E02" in answer
                invalid = await session.call_tool("scan_text", {"start": 20, "end": 10, "interval": 1,
                                                                  "region": [0, 0, 1, 1], "language": "en"})
                assert invalid.isError

    asyncio.run(exercise())
    assert {tool["function"]["name"] for tool in requests[0]["tools"]} == {"get_episode_list", "scan_text", "find_text_pattern"}
    missed = json.loads(requests[2]["messages"][-1]["content"])
    assert isinstance(missed, dict), missed
    assert missed["observations"] == []
    found = json.loads(requests[3]["messages"][-1]["content"])
    assert [obs["seconds"] for obs in found["observations"]] == [90, 91, 92]
    events = [json.loads(line) for line in log.getvalue().splitlines()]
    assert sum(item["event"] == "mcp.request" for item in events) == 4
    assert sum(item["event"] == "ollama.response" for item in events) == 4
    assert events[-1]["payload"]["tool_calls"] == 3
    story = render_story(read_events(io.StringIO(log.getvalue())))
    assert "Find the title" in story
    assert "No readable text was found" in story
    assert story.index("No readable text was found") < story.index('"SECOND WIND"')
    assert "S01E02" in story
    assert "3 MCP tool calls, 4 model requests, 36 sampled frames, 36 OCR calls" in story
    assert "Investigation incomplete" in render_story(events[:-1])


def test_investigation_story_displays_video_path_for_live_and_replay(tmp_path):
    video = r"E:\Episodes\Buffy\Buffy  Season 4_00.mkv"
    original = tmp_path / "trace.jsonl"
    with original.open("w", encoding="utf-8") as stream:
        Trace(stream).record("mcp.start", {"args": ["episode_mcp.py", "--video", video]})
    expected = f"# Episode Finder investigation\n\n**Video** `{video}`"
    with original.open(encoding="utf-8") as stream:
        assert render_story(read_events(stream)).startswith(expected)
    replay = io.StringIO()
    Trace(replay).record("replay.source", {"trace": str(original)})
    assert render_story(read_events(io.StringIO(replay.getvalue()))).startswith(expected)


def test_tool_budget():
    async def exercise():
        async with stdio_client(StdioServerParameters(command=sys.executable, args=["-m", SERVER, "--demo"])) as streams:
            async with ClientSession(*streams) as session:
                await session.initialize()
                answer = await investigate(session, lambda _: tool_call("get_episode_list"), "fake", "Find it",
                                           Trace(io.StringIO()), max_tool_calls=1)
                assert answer == "Unresolved: tool-call budget exhausted."
    asyncio.run(exercise())


def test_default_interval_and_separate_ocr_budget():
    async def exercise():
        async with stdio_client(StdioServerParameters(command=sys.executable, args=["-m", SERVER, "--demo"])) as streams:
            async with ClientSession(*streams) as session:
                await session.initialize()
                arguments = {"start": 0, "end": 120, "region": [0, .3, 1, .7], "language": "en"}
                response = await session.call_tool("scan_text", arguments)
                result = json.loads(response.content[0].text)
                assert result["interval"] == .5
                assert result["sampled_frames"] == result["ocr_calls"] == 240
                assert result["scanned_window"] == [0, 119.5]
                assert result["remaining_frames"] == 720
                assert result["remaining_ocr_calls"] == 0
                assert (await session.call_tool("scan_text", arguments)).isError
    asyncio.run(exercise())


def test_relative_scan_duration_uses_absolute_landmark_time():
    server = episode_mcp.make_server(demo=True)

    async def exercise():
        return await server.call_tool("scan_text", {"start": 335, "duration_seconds": 30,
                                                    "region": [0, 0, 1, 1], "language": "en"})

    response = asyncio.run(exercise())
    blocks = response[0] if isinstance(response, tuple) else response
    result = json.loads(blocks[0].text)
    assert result["requested_window"] == result["scanned_window"] == [335, 365]
    assert result["sampled_frames"] == 61


@pytest.mark.parametrize("fails", [False, True])
def test_agent_writes_story_automatically(tmp_path, monkeypatch, fails):
    log = tmp_path / "investigation.jsonl"

    async def fake_run(args, trace):
        if fails:
            raise RuntimeError("Model unavailable")
        trace.record("final", {"answer": "Matched S01E02", "tool_calls": 0})
        return "Matched S01E02"

    monkeypatch.setattr(episode_agent, "run", fake_run)
    argv = ["--demo", "--log", str(log)]
    if fails:
        with pytest.raises(RuntimeError, match="Model unavailable"):
            episode_agent_cli.main(argv)
    else:
        episode_agent_cli.main(argv)
    story = log.with_suffix(".md").read_text(encoding="utf-8")
    assert log.exists()
    assert ("Model unavailable" if fails else "Matched S01E02") in story


def test_default_logs_are_grouped_by_investigation(tmp_path, monkeypatch):
    async def fake_run(args, trace):
        trace.record("final", {"answer": "Matched S01E02", "tool_calls": 0})
        return "Matched S01E02"

    monkeypatch.setattr(episode_agent, "run", fake_run)
    monkeypatch.setattr(episode_agent, "INVESTIGATIONS_DIR", tmp_path / "investigations")
    episode_agent_cli.main(["--demo"])
    episode_agent_cli.main(["--demo"])
    folders = list((tmp_path / "investigations").iterdir())
    assert len(folders) == 2
    for folder in folders:
        assert {path.name for path in folder.iterdir()} == {"trace.jsonl", "story.md"}


def test_mcp_episode_list_uses_epguides_once(monkeypatch):
    calls = []
    guide = {"source": "https://epguides.com/Example/", "season": 2, "cache_hit": True,
             "episodes": [{"id": "S02E01", "title": "Second Wind"}]}

    def load(source, season, *, refresh):
        calls.append((source, season, refresh))
        return guide

    monkeypatch.setattr(episode_mcp, "load_epguides", load)
    server = episode_mcp.make_server(guide=guide["source"], season=2)

    async def exercise():
        await server.call_tool("get_episode_list", {})
        await server.call_tool("get_episode_list", {})

    asyncio.run(exercise())
    assert calls == [(guide["source"], 2, False)]


def test_landmark_tool_reuses_locate_breaks(monkeypatch, tmp_path):
    import vidutils.breaks.locate_breaks as locate_breaks

    reference = tmp_path / "reference.png"
    reference.touch()
    calls = []

    def match(video, references, **kwargs):
        calls.append((video, references, kwargs))
        return [locate_breaks.ReferenceMatch(50.5, references[0], 42.0)]

    monkeypatch.setattr(locate_breaks, "find_reference_matches", match)
    server = episode_mcp.make_server(video=Path("video.mkv"), guide="https://epguides.com/Example/",
                                    reference=reference)

    async def exercise():
        return await server.call_tool("find_landmark", {"start": 0, "end": 120})

    response = asyncio.run(exercise())
    blocks = response[0] if isinstance(response, tuple) else response
    result = json.loads(blocks[0].text)
    assert result["matches"] == [{"seconds": 50.5, "distance": 42.0}]
    assert calls[0][0:2] == (Path("video.mkv"), [reference])
    assert calls[0][2]["start_at_s"] == 0 and calls[0][2]["stop_at_s"] == 120
    assert calls[0][2]["sample_interval_s"] == .5 and calls[0][2]["min_tail_s"] is None


def test_closing_landmark_uses_tail_and_mask(monkeypatch, tmp_path):
    import av
    import vidutils.breaks.locate_breaks as locate_breaks
    from contextlib import nullcontext
    from types import SimpleNamespace

    reference = tmp_path / "closing.png"
    reference.touch()
    calls = []

    def match(video, references, **kwargs):
        calls.append((video, references, kwargs))
        return [locate_breaks.ReferenceMatch(990.5, references[0], 42.0)]

    monkeypatch.setattr(locate_breaks, "find_reference_matches", match)
    container = SimpleNamespace(streams=SimpleNamespace(video=[SimpleNamespace(duration=None)]),
                                duration=1000 * av.time_base)
    monkeypatch.setattr(av, "open", lambda _: nullcontext(container))
    server = episode_mcp.make_server(video=Path("video.mkv"), guide="https://epguides.com/Example/",
                                    closing_reference=reference)

    async def exercise():
        return await server.call_tool("find_closing_landmark", {"ignore_y_band": [1/3, 2/3]})

    response = asyncio.run(exercise())
    blocks = response[0] if isinstance(response, tuple) else response
    result = json.loads(blocks[0].text)
    assert result["matches"] == [{"seconds": 990.5, "distance": 42.0}]
    assert result["requested_window"] == [970, 1000]
    assert calls[0][2]["ignore_y_band"] == (1/3, 2/3)
    assert calls[0][2]["min_tail_s"] is None


def test_production_code_is_approximate_guide_neighborhood(tmp_path):
    guide = tmp_path / "guide.json"
    guide.write_text(json.dumps([{"id": f"S04E{i:02d}", "title": str(i)} for i in range(10, 19)]), encoding="utf-8")
    server = episode_mcp.make_server(guide=guide)

    async def exercise():
        return await server.call_tool("production_code_candidates", {"code": "4ADH12", "tolerance": 2})

    response = asyncio.run(exercise())
    blocks = response[0] if isinstance(response, tuple) else response
    result = json.loads(blocks[0].text)
    assert result["approximate"] is True
    assert result["nominal_episode"] == 12
    assert [episode["id"] for episode in result["candidates"]] == [f"S04E{i:02d}" for i in range(10, 15)]

    async def ambiguous_code():
        return await server.call_tool("production_code_candidates", {
            "code": "4ADHI2", "tolerance": 2, "allow_ocr_substitutions": True})

    response = asyncio.run(ambiguous_code())
    blocks = response[0] if isinstance(response, tuple) else response
    result = json.loads(blocks[0].text)
    assert result["code"] == "4ADHI2"
    assert result["normalized_code"] == "4ADH12"
    assert result["nominal_episode"] == 12

    async def other_numbering_convention():
        return await server.call_tool("production_code_candidates", {
            "code": "5VIO", "season_override": 4, "tolerance": 2, "allow_ocr_substitutions": True})

    response = asyncio.run(other_numbering_convention())
    blocks = response[0] if isinstance(response, tuple) else response
    result = json.loads(blocks[0].text)
    assert result["normalized_code"] == "5V10"
    assert result["nominal_season"] == 4 and result["nominal_episode"] == 10
    assert [episode["id"] for episode in result["candidates"]] == ["S04E10", "S04E11", "S04E12"]

    async def mixed_prefix():
        return await server.call_tool("production_code_candidates", {
            "code": "4X88I2", "season_override": 4, "tolerance": 2, "allow_ocr_substitutions": True})

    response = asyncio.run(mixed_prefix())
    blocks = response[0] if isinstance(response, tuple) else response
    result = json.loads(blocks[0].text)
    assert result["normalized_code"] == "4X8812"
    assert result["nominal_episode"] == 12


def test_find_transitions_filters_fades_to_dark_and_reports_following_events(tmp_path, monkeypatch):
    from vidutils.episode.video_probes import Transition
    import vidutils.episode.video_probes as video_probes

    calls = []

    def scan(video, window, **kwargs):
        calls.append((video, window, kwargs))
        return (Transition("fade_out", 1, 2, 100, 55),
                Transition("fade_out", 5, 6, 55, 8),
                Transition("dark_interval", 5.9, 7, 9, 7),
                Transition("fade_in", 7, 8, 7, 100))

    monkeypatch.setattr(video_probes, "scan_transitions", scan)
    guide = tmp_path / "guide.json"
    guide.write_text('[{"id":"S02E01","title":"Title"}]', encoding="utf-8")
    server = episode_mcp.make_server(video=Path("video.mkv"), guide=guide)

    async def exercise():
        response = await server.call_tool("find_transitions", {"start": 0, "end": 10, "kind": "fade_out", "near_black": True})
        blocks = response[0] if isinstance(response, tuple) else response
        return json.loads(blocks[0].text)

    result = asyncio.run(exercise())
    assert result["total_matches"] == 1
    event, = result["events"]
    assert event["start"] == 5 and event["end"] == 6
    assert event["following_dark_intervals"][0]["end"] == 7
    assert event["following_fade_ins"][0]["end"] == 8
    assert event["title_search_window"] == [0, 13]
    assert calls[0][1] == (0, 10)
    assert calls[0][2]["dark_luma"] == 10


def test_find_transitions_adaptive_fast_fade_and_vicinity(tmp_path, monkeypatch):
    from vidutils.episode.video_probes import Transition
    import vidutils.episode.video_probes as video_probes

    calls = []

    def scan(video, window, **kwargs):
        calls.append(kwargs)
        if kwargs["min_duration"] >= .4:
            return ()
        return (Transition("fade_out", 355.96, 356.32, 49.69, 11.48),
                Transition("dark_interval", 356.16, 358.48, 23.54, 24.56),
                Transition("fade_in", 358.04, 358.64, 14.42, 28.04))

    monkeypatch.setattr(video_probes, "scan_transitions", scan)
    guide = tmp_path / "guide.json"
    guide.write_text('[{"id":"S04E01","title":"Example"}]', encoding="utf-8")
    server = episode_mcp.make_server(video=Path("video.mkv"), guide=guide)

    async def exercise(adaptive):
        response = await server.call_tool("find_transitions", {"start": 350, "end": 365,
            "kind": "fade_out", "near_black": True, "adaptive": adaptive})
        blocks = response[0] if isinstance(response, tuple) else response
        return json.loads(blocks[0].text)

    strict = asyncio.run(exercise(False))
    assert strict["events"] == [] and len(strict["search_passes"]) == 1
    result = asyncio.run(exercise(True))
    assert result["search_passes"][0]["total_matches"] == 0
    assert result["search_passes"][1] == {"interval": .04, "dark_luma": 25,
                                         "min_duration": .12, "total_matches": 1}
    assert result["events"][0]["title_search_window"] == pytest.approx([350.96, 363.64])
    assert calls[-1]["interval"] == .04


def test_planned_workflow_interprets_example_as_variable_code_format():
    import re
    from vidutils.episode.episode_planned_agent import production_pattern, validate_plan_step

    expression = production_pattern("5V05")
    assert re.fullmatch(expression, "5V07")
    assert re.fullmatch(expression, "SV0I")
    assert not re.fullmatch(expression, "5VABC")
    result = validate_plan_step("title", {"language": "he", "region": "bottom_third", "after_seconds": 5})
    assert result["region"] == [0, 2/3, 1, 1]
    with pytest.raises(ValueError, match="duration"):
        validate_plan_step("production", {"example_code": "5V05", "tail_seconds": 2525,
                                         "region": "full_frame", "supporting_text": []})


def test_production_code_selection_retries_empty_model_response(monkeypatch):
    from types import SimpleNamespace
    import vidutils.episode.episode_planned_agent as episode_planned_agent

    requests = []

    def chat(url, request):
        requests.append(request)
        if len(requests) == 1:
            return {"done_reason": "length", "message": {"content": ""}}
        if len(requests) == 2:
            return {"message": {"content": json.dumps({"raw_code": "3A8821", "explanation": "Actual OCR candidate"})}}
        return {"message": {"content": json.dumps({"season_override": None, "explanation": "Leading season digit"})}}

    monkeypatch.setattr(episode_planned_agent, "ollama_chat", chat)
    stream = io.StringIO()
    result = asyncio.run(episode_planned_agent.select_production_code(Trace(stream),
        SimpleNamespace(model="test", url="local", season=4, instructions="Example code 5V05 is a reference."),
        [{"code": "3A8821", "confidence": .84}]))
    assert result["raw_code"] == "3A8821"
    assert result["season_override"] is None
    assert [request["think"] for request in requests] == [False, True, False]
    assert requests[0]["format"] == requests[1]["format"]
    assert "season_override" not in requests[0]["format"]["properties"]
    assert "season_override" in requests[2]["format"]["properties"]
    assert json.loads(requests[2]["messages"][-1]["content"])["raw_code"] == "3A8821"
    assert "selection_retry" in stream.getvalue()


def test_production_code_requires_observation_in_live_video_session(tmp_path):
    guide = tmp_path / "guide.json"
    guide.write_text('[{"id":"S02E05","title":"Example"}]', encoding="utf-8")
    server = episode_mcp.make_server(video=Path("dummy.mkv"), guide=guide)

    async def exercise():
        with pytest.raises(Exception, match="not been observed"):
            await server.call_tool("production_code_candidates", {"code": "5V05", "season_override": 2})

    asyncio.run(exercise())


def test_production_slate_always_uses_english_and_actual_tail(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import av
    import numpy as np
    import vidutils.episode.episode_title_finder as episode_title_finder
    import vidutils.episode.search_episode_title as search_episode_title
    from vidutils.episode.episode_title_finder import TextLine
    from vidutils.core.video_sampling import VideoSample

    stream = SimpleNamespace(duration=120, time_base=1)
    monkeypatch.setattr(av, "open", lambda *_: nullcontext(SimpleNamespace(streams=SimpleNamespace(video=[stream]))))
    calls = []

    def samples(video, start, end, interval):
        calls.append((start, end, interval))
        frame = np.zeros((40, 80, 3), dtype=np.uint8)
        frame[10:12, 20:30] = 255
        yield VideoSample(start, 100, frame)

    def engines(extractor, languages, device):
        assert languages == {"en"}
        return {"en": lambda image: [TextLine("ZX123", (0, 0, 20, 10), .9)]}

    monkeypatch.setattr(episode_title_finder, "sample_video", samples)
    monkeypatch.setattr(search_episode_title, "load_engines", engines)
    guide = tmp_path / "guide.json"
    guide.write_text('[{"id":"S02E01","title":"Example"}]', encoding="utf-8")
    server = episode_mcp.make_server(video=Path("dummy.mkv"), guide=guide)

    async def exercise():
        response = await server.call_tool("scan_production_slate", {"tail_seconds": 20})
        blocks = response[0] if isinstance(response, tuple) else response
        return json.loads(blocks[0].text)

    result = asyncio.run(exercise())
    assert calls == [(100.0, 120.0, .5)]
    assert result["language"] == "en"
    assert not result["single_line"] and not result["temporal"]
    assert result["observations"][0]["lines"][0]["text"] == "ZX123"
    assert result["tail_seconds"] == 20
    assert result["code_candidates"][0]["code"] == "ZX123"


def test_slate_code_candidates_rank_standalone_ocr_with_credit_context():
    def line(text, confidence=.8):
        return {"text": text, "confidence": confidence, "box": [10, 10, 30, 20]}

    observations = [
        {"seconds": 10, "lines": [line("SUMEVIO"), line("Guest starring") ]},
        {"seconds": 11, "lines": [line("Copyright 2000"), line("4XQ07", .7), line("All rights reserved")]},
        {"seconds": 12, "lines": [line("Copyright 2000"), line("4XQ07", .9), line("SVOS")]},
    ]
    candidates = episode_mcp.slate_code_candidates(observations)
    assert candidates[0]["code"] == "4XQ07"
    assert candidates[0]["seconds"] == 12
    assert candidates[0]["source_seconds"] == [11, 12]
    assert candidates[0]["supporting_phrases"] == ["copyright"]
    assert {candidate["code"] for candidate in candidates} == {"4XQ07", "SVOS", "SUMEVIO"}
    assert [candidate["code"] for candidate in episode_mcp.slate_code_candidates(observations, r"4XQ\d{2}")] == ["4XQ07"]


def test_persistent_text_uses_actual_track_samples_and_both_polarities(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    import vidutils.episode.search_episode_title as search_episode_title
    import vidutils.episode.video_probes as video_probes
    from vidutils.episode.episode_title_finder import TextLine
    from vidutils.episode.video_probes import GlyphTrack

    composite = np.full((80, 160, 3), 255, dtype=np.uint8)
    cv2.putText(composite, "TITLE", (30, 45), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 2)
    track = GlyphTrack(1, 2, (30, 30, 100, 45), 4, (1, 1.5, 2), 100, 5)
    monkeypatch.setattr(video_probes, "track_glyphs", lambda *a, **kw: (track,))
    monkeypatch.setattr(video_probes, "composite_glyphs_with_samples", lambda *a, **kw: (
        composite, [(1, 10, (80, 160)), (1.5, 15, (80, 160)), (2, 20, (80, 160))]))
    recognize = lambda crop: [TextLine("TITLE", (0, 0, crop.shape[1], crop.shape[0]), .9)]
    monkeypatch.setattr(search_episode_title, "load_hebrew_engines", lambda *_: (recognize, recognize))
    guide = tmp_path / "guide.json"
    guide.write_text('[{"id":"S02E01","title":"Title"}]', encoding="utf-8")
    server = episode_mcp.make_server(video=Path("dummy.mkv"), guide=guide, evidence_dir=tmp_path / "evidence")

    async def exercise():
        response = await server.call_tool("scan_persistent_text", {"start": 0, "end": 3,
            "region": [0, 0, 1, 1], "language": "he"})
        blocks = response[0] if isinstance(response, tuple) else response
        return json.loads(blocks[0].text)

    result = asyncio.run(exercise())
    assert result["sampled_frames"] == 3 and result["ocr_calls"] == 2
    assert [observation["polarity"] for observation in result["observations"]] == ["bright", "dark"]
    assert all(observation["source_seconds"] == [1, 1.5, 2] and observation["method"] == "temporal"
               for observation in result["observations"])
    assert all((tmp_path / observation["evidence_file"]).exists() for observation in result["observations"])


def test_scan_around_calculates_window_and_uses_common_budget(tmp_path):
    server = episode_mcp.make_server(demo=True, reference=tmp_path / "reference.png")

    async def exercise():
        response = await server.call_tool("scan_around", {
            "center": 92, "before_seconds": 2, "after_seconds": 1,
            "region": [0, .3, 1, .7], "language": "en", "interval": 1})
        blocks = response[0] if isinstance(response, tuple) else response
        result = json.loads(blocks[0].text)
        assert result["requested_window"] == [90, 93]
        assert result["remaining_frames"] == 956
        assert [obs["seconds"] for obs in result["observations"]] == [90, 91, 92]

    asyncio.run(exercise())


def test_candidate_review_groups_actual_reads_and_resolves_ids():
    from vidutils.episode.episode_candidate_review import choose_evidence, text_runs

    observations = [
        {"seconds": 99.5, "text": "שיחרור", "language": "he", "confidence": .80},
        {"seconds": 100.0, "text": "שיחרור", "language": "he", "confidence": .95},
        {"seconds": 103.0, "text": "שיחרור", "language": "he", "confidence": .75},
    ]
    runs = text_runs(observations, 100, "he")
    assert len(runs) == 2
    assert runs[0]["count"] == 2
    assert runs[0]["text"] == "שיחרור"
    assert runs[0]["seconds"] == 100.0
    guide = [{"id": "S04E14", "title": "Release"}]
    candidates = [{"code": "4ADHI4", "normalized_code": "4ADH14", "candidates": guide}]
    selection = {"episode_id": "S04E14", "title_run_id": "T01", "raw_code": "4ADHI4", "explanation": "Release"}
    result = choose_evidence(selection, guide, runs, candidates)
    assert result["actual_title_text"] == "שיחרור"
    assert result["title_timestamp"] == 100.0
    assert result["code_neighborhood_supports_title_match"]
    assert choose_evidence({**selection, "title_run_id": "unresolved"}, guide, runs, candidates)["episode_id"] is None


def test_compare_text_suggestions_mcp_preserves_ocr_and_character_differences(tmp_path):
    guide = tmp_path / "guide.json"
    guide.write_text(json.dumps([{"id": "S02E08", "title": "The Dark Age"}]), encoding="utf-8")
    server = episode_mcp.make_server(guide=guide)

    async def exercise():
        response = await server.call_tool("compare_text_suggestions", {"suggestions": ["תקופה אפלה", "העידן האפל"],
            "observations": {"T01": ["העידו האפל", "העידו האלי"], "T02": ["שלום"]}})
        blocks = response[0] if isinstance(response, tuple) else response
        return json.loads(blocks[0].text)

    result = asyncio.run(exercise())
    match = result["matches"][0]
    assert match["observation_id"] == "T01"
    assert match["observed_text"] == "העידו האפל"
    assert match["suggestion"] == "העידן האפל"
    assert match["similarity"] == pytest.approx(.9)
    assert match["edit_distance"] == 1
    assert match["edit_similarity"] == pytest.approx(.9)
    assert match["differences"] == [{"observed": "ו", "suggested": "ן", "operation": "replace"}]
    assert {item["suggestion"] for item in result["suggestion_matches"]} == {"תקופה אפלה", "העידן האפל"}

    from vidutils.episode.episode_candidate_review import choose_evidence
    episode = {"id": "S02E08", "title": "The Dark Age"}
    run = {"id": "T01", "text": match["observed_text"], "seconds": 204.501}
    selection = {"episode_id": episode["id"], "title_run_id": "T01", "raw_code": "unresolved", "explanation": "One substitution"}
    answer = choose_evidence(selection, [episode], [run], [], [{"episode": episode, "matches": result["matches"]}])
    assert answer["actual_title_text"] == "העידו האפל"
    assert answer["translation_match"] == match


def test_levenshtein_ranking_and_normalization():
    from vidutils.episode.episode_title_finder import compare_text_suggestions, levenshtein_distance

    assert levenshtein_distance("", "abc") == 3
    assert levenshtein_distance("kitten", "sitting") == 3
    assert levenshtein_distance("שד", "טד") == 1
    assert levenshtein_distance("ביצים שרוחות", "ביצים סרוחות") == 1
    result = compare_text_suggestions(["Ted!", "Teddy"], {"T01": ["TED"], "T02": ["Teddi"]},
                                      rank_by="edit_similarity")
    assert result["rank_by"] == "edit_similarity"
    assert result["matches"][0]["edit_distance"] == 0
    assert result["matches"][1]["edit_distance"] == 1
    assert result["matches"][1]["edit_similarity"] == pytest.approx(.8)
    assert result["matches"][1]["suggestion"] == "Teddy"


def test_translation_review_proposes_before_seeing_ocr(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import vidutils.episode.episode_candidate_review as episode_candidate_review
    actual = "העידו האפל"
    source = tmp_path / "trace.jsonl"
    with source.open("w", encoding="utf-8") as stream:
        trace = Trace(stream)
        trace.record("mcp.request", {"name": "get_episode_list"})
        trace.record("mcp.response", {"structuredContent": {"episodes": [{"id": "S02E08", "title": "The Dark Age"}]}})
        trace.record("selected_transition", {"seconds": 201})
        trace.record("mcp.request", {"name": "find_text_pattern"})
        trace.record("mcp.response", {"structuredContent": {"tail_seconds": 20, "requested_window": [2480, 2500],
                     "confirmed_matches": [{"text": "5V08"}]}})
        trace.record("mcp.request", {"name": "scan_text"})
        trace.record("mcp.response", {"structuredContent": {"language": "he", "observations": [
                     {"seconds": 204, "lines": [{"text": actual, "confidence": .85}]}]}})

    requests = []

    def chat(url, request):
        evidence = json.loads(request["messages"][-1]["content"])
        requests.append(evidence)
        if len(requests) == 1:
            assert evidence == {"guide_title": "The Dark Age"}
            answer = {"suggestions": ["תקופה אפלה", "העידן השחור"]}
        elif len(requests) == 2:
            assert evidence == {"guide_title": "The Dark Age"}
            answer = {"literal": "העידן האפל", "natural_alternative": "תקופה אפלה",
                      "synonym_alternative": "", "idiomatic_alternative": "", "name_transliteration": ""}
        elif len(requests) == 3:
            comparison = evidence["translation_comparison"]
            assert comparison["suggestions"] == ["תקופה אפלה", "העידן השחור", "העידן האפל"]
            assert comparison["matches"][0]["suggestion"] == "העידן האפל"
            answer = {"title_run_id": "T01", "explanation": "One OCR substitution"}
        else:
            assert evidence["translation_comparisons"][0]["matches"][0]["observed_text"] == actual
            answer = {"episode_id": "S02E08", "title_run_id": "T01", "raw_code": "5V08", "explanation": "One OCR substitution"}
        return {"message": {"content": json.dumps(answer, ensure_ascii=False)}}

    monkeypatch.setattr(episode_candidate_review, "ollama_chat", chat)
    args = SimpleNamespace(trace=source, output=tmp_path / "review", language="he", focus_seconds=5,
                           allow_tail_ocr=True, tolerance=2, season_override=2, model="test-model", url="unused", instructions="")
    result = asyncio.run(episode_candidate_review.review(args))
    assert len(requests) == 4
    assert result["episode_id"] == "S02E08"
    assert result["actual_title_text"] == actual
    assert result["translation_match"]["suggestion"] == "העידן האפל"


def test_candidate_review_requires_opt_in_to_tail_ocr_without_closing_match():
    from vidutils.episode.episode_candidate_review import collect_evidence

    def exchange(name, result):
        return [{"event": "mcp.request", "payload": {"name": name}},
                {"event": "mcp.response", "payload": {"structuredContent": result}}]

    events = [{"event": "mcp.start", "payload": {"args": ["--closing-reference", "closing.png"]}}]
    events += exchange("get_episode_list", {"episodes": [{"id": "S04E20", "title": "Sacrifice"}]})
    events += exchange("find_landmark", {"matches": [{"seconds": 200}]})
    events += exchange("find_closing_landmark", {"matches": [], "requested_window": [2470, 2500]})
    with pytest.raises(ValueError, match="closing match"):
        collect_evidence(events)
    _, opening, closing, _, _, closing_window, _ = collect_evidence(events, allow_tail_ocr=True)
    assert opening == [{"seconds": 200}]
    assert closing == []
    assert closing_window == [2470, 2500]
    events = events[1:-2] + exchange("find_text_pattern", {"tail_seconds": 30, "requested_window": [2470, 2500]})
    _, _, closing, reference, _, closing_window, _ = collect_evidence(events, allow_tail_ocr=True)
    assert not closing and reference is None and closing_window == [2470, 2500]


def test_discovery_replay_keeps_multiple_landmarks_and_actual_multiline_title():
    from vidutils.episode.episode_candidate_review import collect_evidence

    def exchange(name, result):
        return [{"event": "mcp.request", "payload": {"name": name}},
                {"event": "mcp.response", "payload": {"structuredContent": result}}]

    events = exchange("get_episode_list", {"episodes": [{"id": "S03E21", "title": "Example"}]})
    events += exchange("scan_production_slate", {"requested_window": [2480, 2500], "language": "en", "observations": []})
    events += [{"event": "selected_production_code", "payload": {"code": "3X8821"}}]
    events += [{"event": "selected_transition", "payload": {"seconds": 200, "title_search_window": [195, 210]}}]
    events += [{"event": "selected_transition", "payload": {"seconds": 220, "title_search_window": [215, 230]}}]
    events += exchange("scan_text", {"language": "he", "observations": [{"seconds": 223, "lines": [
        {"text": "מה התחום שלי", "confidence": .9}, {"text": "חלק א", "confidence": .8}]}]})
    _, opening, _, _, observations, window, codes = collect_evidence(events, allow_tail_ocr=True, compare_all_landmarks=True)
    assert [landmark["seconds"] for landmark in opening] == [200, 220]
    assert window == [2480, 2500] and codes == {"3X8821"}
    assert observations[-1]["text"] == "מה התחום שלי חלק א"
    assert observations[-1]["seconds"] == 223


def test_discovery_review_rejects_unobserved_code_or_unsupported_title():
    from vidutils.episode.episode_candidate_review import validate_review_selection

    selection = {"episode_id": "S03E21", "title_run_id": "T02", "raw_code": "3X8821", "explanation": "Title evidence"}
    reviews = [{"episode": {"id": "S03E21"}, "title_run_id": "T02", "supported": True}]
    assert validate_review_selection(selection, reviews, ["3X8821"]) == selection
    assert validate_review_selection({**selection, "raw_code": "4ADH14"}, reviews, ["3X8821"])["episode_id"] == "unresolved"
    assert validate_review_selection({**selection, "title_run_id": "T01"}, reviews, ["3X8821"])["episode_id"] == "unresolved"
    assert validate_review_selection(selection, [{**reviews[0], "supported": False}], ["3X8821"])["episode_id"] == "unresolved"


def test_select_and_translate_title_are_independent_bounded_tasks():
    from vidutils.episode.episode_candidate_review import select_title_runs, translate_observed_title

    runs = [{"id": "T01", "text": "באפי ציידת הערפדים", "variants": ["באפי ציידת הערפדים"], "landmark_seconds": 310},
            {"id": "T02", "text": "טקס הסיום חלק א", "variants": ["טקס הסיום חלק א"], "landmark_seconds": 356}]
    requests = []

    async def chat(trace, prompt, evidence, schema, think):
        requests.append(evidence)
        if len(requests) == 1:
            return {"run_ids": [], "explanation": "Series title"}
        if len(requests) == 2:
            return {"run_ids": ["T02"], "explanation": "Two-part title"}
        return {"english_translation": "Graduation ceremony part I", "possible_correction": "", "explanation": "Literal translation"}

    async def exercise():
        trace = Trace(io.StringIO())
        selected = await select_title_runs(chat, trace, runs, "Hebrew")
        assert [run["id"] for run in selected] == ["T02"]
        return await translate_observed_title(chat, trace, selected[0], "Hebrew")

    result = asyncio.run(exercise())
    assert result["observation_id"] == "T02"
    assert len(requests[0]["ocr_runs"]) == len(requests[1]["ocr_runs"]) == 1
    assert requests[2] == {"ocr_text": runs[1]["text"], "ocr_variants": runs[1]["variants"]}


def test_find_text_pattern_confirms_support_on_same_frame_and_stops(tmp_path, monkeypatch):
    import numpy as np
    import vidutils.episode.episode_title_finder as episode_title_finder
    import vidutils.episode.search_episode_title as search_episode_title
    from vidutils.episode.episode_title_finder import TextLine
    from vidutils.core.video_sampling import VideoSample

    def samples(*args):
        for i in range(6):
            image = np.full((80, 100, 3), i * 20, dtype=np.uint8)
            image[20:25, 30:35] = 255
            yield VideoSample(float(i), i, image)

    recognized = []

    def recognize(crop):
        frame = int(crop[0, 0, 0]) // 20
        full = crop.shape[:2] == (80, 100)
        recognized.append((frame, full))
        text = ("Copyright All Rights Reserved" if frame >= 2 else "Other text") if full else ("nothing" if frame == 0 else "ZX123")
        yield TextLine(text, (0, 0, 10, 10), .95)

    monkeypatch.setattr(episode_title_finder, "sample_video", samples)
    monkeypatch.setattr(search_episode_title, "load_engines", lambda *_: {"en": recognize})
    guide = tmp_path / "guide.json"
    guide.write_text('[{"id":"S01E01","title":"Title"}]', encoding="utf-8")
    server = episode_mcp.make_server(video=Path("dummy.mkv"), guide=guide, evidence_dir=tmp_path / "evidence")

    async def exercise():
        response = await server.call_tool("find_text_pattern", {"pattern": r"ZX\d{3}", "region": [.2, .2, .6, .6],
            "language": "en", "start": 0, "end": 5, "interval": 1, "supporting_text": ["Copyright", "All Rights Reserved"],
            "minimum_support": 2, "minimum_confirmations": 2})
        blocks = response[0] if isinstance(response, tuple) else response
        return json.loads(blocks[0].text)

    result = asyncio.run(exercise())
    assert result["found"] and result["stopped_early"]
    assert result["scanned_window"] == [0, 3]
    assert result["sampled_frames"] == 4 and result["ocr_calls"] == 7
    assert recognized == [(0, False), (1, False), (1, True), (2, False), (2, True), (3, False), (3, True)]
    assert [hit["support_satisfied"] for hit in result["matches"]] == [False, True, True]
    assert result["confirmed_matches"] == [{"text": "ZX123", "distinct_frames": 2}]
    assert result["matches"][1]["supporting_observation"]["pts"] == 2
    assert result["remaining_ocr_calls"] == 233
    assert (tmp_path / result["matches"][1]["supporting_observation"]["evidence_file"]).exists()


def test_find_text_pattern_tail_and_missing_support_in_demo():
    server = episode_mcp.make_server(demo=True)

    async def exercise():
        response = await server.call_tool("find_text_pattern", {"pattern": "SECOND WIND", "language": "en",
            "region": [0, .3, 1, .7], "tail_seconds": 35, "interval": 1, "supporting_text": ["missing"]})
        blocks = response[0] if isinstance(response, tuple) else response
        return json.loads(blocks[0].text)

    result = asyncio.run(exercise())
    assert result["requested_window"] == [85, 120]
    assert not result["found"] and not result["stopped_early"]
    assert len(result["matches"]) == 3
    assert all(not hit["support_satisfied"] for hit in result["matches"])


def test_temporal_default_and_actual_ocr_evidence(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    import vidutils.episode.episode_title_finder as episode_title_finder
    import vidutils.episode.search_episode_title as search_episode_title
    from vidutils.episode.episode_title_finder import TextLine
    from vidutils.core.video_sampling import VideoSample

    images = []
    for background in (20, 40, 60):
        image = np.full((96, 192, 3), background, dtype=np.uint8)
        cv2.putText(image, "TITLE", (42, 86), cv2.FONT_HERSHEY_SIMPLEX, .7, (240,) * 3, 2)
        images.append(image)

    def samples(*args):
        for i, image in enumerate(images):
            yield VideoSample(i * .2, i, image)

    recognized = []

    def recognize(crop):
        recognized.append(crop.copy())
        h, w = crop.shape[:2]
        yield TextLine("TITLE", (0, 0, w, h), .95)

    monkeypatch.setattr(episode_title_finder, "sample_video", samples)
    monkeypatch.setattr(search_episode_title, "load_hebrew_engines", lambda *_: (recognize, recognize))
    guide = tmp_path / "guide.json"
    guide.write_text('[{"id":"S01E01","title":"Title"}]', encoding="utf-8")
    evidence_dir = tmp_path / "evidence"
    server = episode_mcp.make_server(video=Path("dummy.mkv"), guide=guide, evidence_dir=evidence_dir)

    async def exercise():
        return await server.call_tool("scan_text", {"start": 0, "end": .4, "interval": .2,
                                                     "region": [0, 2/3, 1, 1], "language": "he", "single_line": True})

    response = asyncio.run(exercise())
    blocks = response[0] if isinstance(response, tuple) else response
    result = json.loads(blocks[0].text)
    assert result["temporal"] is True
    assert [obs["method"] for obs in result["observations"]] == ["frame", "temporal", "temporal"]
    assert result["observations"][-1]["source_seconds"] == [0, .2, .4]
    assert len(result["evidence"]) == len(recognized) == 3
    for entry, expected in zip(result["evidence"], recognized, strict=True):
        np.testing.assert_array_equal(cv2.imread(str(tmp_path / entry["file"])), expected)
    assert result["evidence"][-1]["composite_file"]
    assert (tmp_path / result["evidence"][-1]["composite_file"]).is_file()
    from vidutils.episode.episode_investigation_story import describe_result
    assert f"[OCR input]({result['evidence'][-1]['file']})" in describe_result("scan_text", result)
