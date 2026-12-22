"""Eight progressively harder MCP and agent exercises, using fictional observations.

Run one exercise or the full lesson. The model stand-ins adapt to the returned
state, and the production search controller calls actual simulated MCP tools.
These tests are deterministic; they do not require Ollama or OCR models.
"""

import asyncio
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp")
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from vidutils.episode.episode_agent import Trace
import vidutils.episode.episode_mcp as episode_mcp
import vidutils.episode.episode_planned_agent as episode_planned_agent
import vidutils.episode.episode_search_agent as episode_search_agent
from vidutils.episode.episode_candidate_review import choose_evidence, validate_review_selection
from vidutils.episode.episode_lesson_simulator import BOTTOM, call_lesson_tool, make_lesson_server
from vidutils.episode.episode_investigation_story import read_events


SIMULATOR = "vidutils.cli.episode_lesson_simulator"
TITLE = "הדרך הביתה חלק א"
SETTINGS = SimpleNamespace(model="lesson-model", url="unused", instructions="Find the Hebrew episode title near a fade.")
FADE_PLAN = {"start": 0, "end": 480, "region": [0, 0, 1, 1]}
TITLE_PLAN = {"language": "he", "region": list(BOTTOM)}


def action(name, explanation):
    return {"action": name, "explanation": explanation}


def fade_args(start, end):
    return {"start_time": start, "end_time": end, "region": "full_frame", "relaxed": False}


def title_args(landmark_id, mode="multiline_temporal"):
    return {"landmark_id": landmark_id, "start_time": "", "end_time": "", "region": "bottom_third",
            "interval": .5, "ocr_mode": mode}


def run_controller(monkeypatch, scenario, decisions, *, unresolved=False):
    """Drive the real controller with scripted responses that inspect actual MCP results."""
    server = make_lesson_server(scenario)
    script = iter(decisions)
    calls = []
    requests = []
    stream = io.StringIO()

    def chat(url, request):
        evidence = json.loads(request["messages"][-1]["content"])
        requests.append(evidence)
        decision = next(script)
        answer = decision(evidence) if callable(decision) else decision
        return {"message": {"content": json.dumps(answer, ensure_ascii=False)}}

    async def call(name, arguments):
        calls.append((name, arguments))
        return await call_lesson_tool(server, name, arguments)

    monkeypatch.setattr(episode_search_agent, "ollama_chat", chat)
    investigation = episode_search_agent.search_title_as_agent(SETTINGS, Trace(stream), call, FADE_PLAN, TITLE_PLAN)
    if unresolved:
        with pytest.raises(ValueError, match="without requesting an evidence review"):
            asyncio.run(investigation)
    else:
        asyncio.run(investigation)
    assert next(script, None) is None, "All scripted model decisions should have been used"
    return calls, requests, list(read_events(io.StringIO(stream.getvalue())))


def test_lesson_01_discover_a_tool_and_read_an_observation():
    """A client discovers a schema, calls a simulated server, and receives evidence."""
    async def example():
        async with stdio_client(StdioServerParameters(command=sys.executable,
                args=["-m", SIMULATOR, "--scenario", "direct", "--stdio"])) as streams:
            async with ClientSession(*streams) as client:
                await client.initialize()
                tools = (await client.list_tools()).tools
                scan = next(tool for tool in tools if tool.name == "scan_text")
                assert {"start", "end", "region", "language"} <= set(scan.inputSchema["required"])
                response = await client.call_tool("scan_text", {
                    "start": 102, "end": 105, "region": list(BOTTOM), "language": "he"})
                result = response.structuredContent or json.loads(response.content[0].text)
                assert not response.isError
                assert result["simulated"] and result["language"] == "he"
                observed = result["observations"][0]
                assert observed["seconds"] == 103
                assert [line["text"] for line in observed["lines"]] == ["הדרך הביתה", "חלק א"]

    asyncio.run(example())


def test_lesson_02_agent_uses_an_observed_landmark(monkeypatch):
    """The agent picks a fade window, then uses the returned landmark ID for OCR."""
    def choose_landmark(evidence):
        state = evidence["state"]
        assert state["actual_landmarks"][0]["title_search_window"] == [95, 108]
        return title_args(state["actual_landmarks"][0]["id"])

    def review(evidence):
        assert evidence["previous_title_scans"][0]["ocr_runs"][0]["text"] == TITLE
        return action("review", "Observed title is ready to compare")

    calls, _, _ = run_controller(monkeypatch, "direct", [
        action("find_fades", "Search the stated time range"), fade_args("00:00", "03:00"),
        action("scan_title", "Investigate the observed fade"), choose_landmark, review])
    assert [name for name, _ in calls] == ["find_transitions", "scan_text"]
    assert calls[1][1]["start"] == 95 and calls[1][1]["end"] == 108


def test_lesson_03_adapt_when_the_first_window_misses(monkeypatch):
    """An empty result changes the next search window; it is not a failure of MCP."""
    def next_window(evidence):
        assert evidence["previous_fade_searches"][0]["landmark_ids"] == []
        return action("find_fades", "The preferred window missed, so try earlier")

    def scan_args(evidence):
        return title_args(evidence["state"]["actual_landmarks"][0]["id"])

    def review(evidence):
        assert evidence["previous_title_scans"][0]["ocr_runs"][0]["text"] == TITLE
        return action("review", "Title found in the second window")

    calls, _, _ = run_controller(monkeypatch, "window_miss", [
        action("find_fades", "Preferred window"), fade_args("03:00", "06:00"),
        next_window, fade_args("00:00", "03:10"),
        action("scan_title", "A landmark was found"), scan_args, review])
    assert [name for name, _ in calls] == ["find_transitions", "find_transitions", "scan_text"]
    assert (calls[0][1]["start"], calls[0][1]["end"]) == (180, 360)
    assert (calls[1][1]["start"], calls[1][1]["end"]) == (0, 190)


def test_lesson_04_ignore_a_series_title_and_choose_another_landmark(monkeypatch):
    """A real OCR string can still be irrelevant to the episode decision."""
    def first_landmark(evidence):
        assert len(evidence["state"]["actual_landmarks"]) == 2
        return title_args("F01")

    def reject_series_title(evidence):
        assert evidence["previous_title_scans"][0]["ocr_runs"][0]["text"] == "סדרת הדוגמה"
        return action("scan_title", "The first OCR is the series logo, investigate the next fade")

    def accept_title(evidence):
        assert evidence["previous_title_scans"][1]["ocr_runs"][0]["text"] == TITLE
        return action("review", "The second landmark contains the two-line episode title")

    calls, _, events = run_controller(monkeypatch, "competing_landmarks", [
        action("find_fades", "Locate candidates"), fade_args("00:00", "05:00"),
        action("scan_title", "Try the first candidate"), first_landmark,
        reject_series_title, title_args("F02"), accept_title])
    assert [name for name, _ in calls] == ["find_transitions", "scan_text", "scan_text"]
    assert [event["payload"]["id"] for event in events if event["event"] == "selected_transition"] == ["F01", "F02"]


def test_lesson_05_refine_ocr_instead_of_repeating_the_same_search(monkeypatch):
    """Change one preprocessing mode in response to a low-confidence observation."""
    def refine(evidence):
        run = evidence["previous_title_scans"][0]["ocr_runs"][0]
        assert run["confidence"] < .5
        return action("scan_title", "Temporal OCR is garbled, try independent raw frames")

    def review(evidence):
        assert evidence["previous_title_scans"][1]["ocr_runs"][0]["text"] == TITLE
        return action("review", "The raw-frame scan recovered both lines")

    calls, _, _ = run_controller(monkeypatch, "ocr_refinement", [
        action("find_fades", "Locate title window"), fade_args("03:00", "06:00"),
        action("scan_title", "Try temporal multiline OCR"), title_args("F01"),
        refine, title_args("F01", "multiline_raw"), review])
    assert calls[1][1]["temporal"] is True and calls[2][1]["temporal"] is False
    assert calls[1][1]["start"] == calls[2][1]["start"]


def test_lesson_06_missing_evidence_is_an_unresolved_result(monkeypatch):
    """The search controller allows abstention when OCR provides no title."""
    def stop(evidence):
        assert evidence["previous_title_scans"][0]["ocr_runs"] == []
        return action("unresolved", "No title evidence was collected")

    calls, _, events = run_controller(monkeypatch, "missing_title", [
        action("find_fades", "Look for a candidate"), fade_args("00:00", "03:00"),
        action("scan_title", "Read the title window"), title_args("F01"), stop], unresolved=True)
    assert [name for name, _ in calls] == ["find_transitions", "scan_text"]
    assert not any(event["event"] == "search_review_fallback" for event in events)


def test_lesson_07_invalid_and_duplicate_actions_are_not_sent_to_mcp(monkeypatch):
    """An agent receives validation feedback and cannot spend its budget on repeated scans."""
    def recover(evidence):
        assert evidence["recent_errors"] == ["Fade search is outside the requested time window"]
        return action("find_fades", "Use a valid window")

    def duplicate(evidence):
        assert evidence["previous_title_scans"][0]["ocr_runs"][0]["text"] == TITLE
        return action("scan_title", "Request the same scan again")

    def repeat_duplicate(evidence):
        assert "Identical title scan already executed" in evidence["recent_errors"]
        return action("scan_title", "Repeat the rejected action")

    calls, _, events = run_controller(monkeypatch, "direct", [
        action("find_fades", "Invalid window"), fade_args("00:00", "15:00"),
        recover, fade_args("00:00", "03:00"),
        action("scan_title", "Read observed landmark"), title_args("F01"),
        duplicate, title_args("F01"), repeat_duplicate, title_args("F01"), repeat_duplicate, title_args("F01")])
    assert [name for name, _ in calls] == ["find_transitions", "scan_text"]
    assert sum(event["event"] == "search_action_rejected" for event in events) == 4
    assert any(event["event"] == "search_review_fallback" for event in events)


def test_lesson_08_combine_title_translation_and_production_code_with_evidence_validation(tmp_path, monkeypatch):
    """Resolve actual guide/code/title IDs and reject an invented code or unsupported pair."""
    simulator = make_lesson_server("direct")
    stream = io.StringIO()
    requests = []

    def chat(url, request):
        evidence = json.loads(request["messages"][-1]["content"])
        requests.append(evidence)
        if len(requests) == 1:
            assert "season_hint" not in evidence
            assert evidence["candidates"][0]["code"] == "3FX02"
            assert "5V05" not in request["format"]["properties"]["raw_code"]["enum"]
            answer = {"raw_code": "3FX02", "explanation": "Actual standalone code near copyright"}
        else:
            assert evidence["raw_code"] == "3FX02" and "candidates" not in evidence
            answer = {"season_override": None, "explanation": "Keep the observed leading season digit"}
        return {"message": {"content": json.dumps(answer)}}

    monkeypatch.setattr(episode_planned_agent, "ollama_chat", chat)

    async def example():
        guide = (await call_lesson_tool(simulator, "get_episode_list", {}))["episodes"]
        slate = await call_lesson_tool(simulator, "scan_production_slate", {})
        code = await episode_planned_agent.select_production_code(Trace(stream),
            SimpleNamespace(model="lesson", url="unused", season=4, instructions="Example code 5V05 is a reference only."),
            slate["code_candidates"])
        assert code["raw_code"] == "3FX02" and code["season_override"] is None

        # Use the real deterministic guide/code tool for the selected raw code.
        guide_path = tmp_path / "guide.json"
        guide_path.write_text(json.dumps(guide), encoding="utf-8")
        server = episode_mcp.make_server(guide=guide_path)
        neighborhood = await call_lesson_tool(server, "production_code_candidates", {"code": code["raw_code"], "tolerance": 1})
        assert neighborhood["nominal_season"] == 3 and neighborhood["nominal_episode"] == 2

        # The fictional OCR includes a one-character error. Translations are
        # supplied as model suggestions; the real string-comparison function scores them.
        observed = "הדרכ הביתה חלק א"
        scores = await call_lesson_tool(simulator, "compare_text_suggestions", {
            "suggestions": ["הדרך הביתה חלק א", "דרך לבית חלק א"], "observations": {"T01": [observed]}})
        assert scores["matches"][0]["edit_distance"] == 1
        assert scores["matches"][0]["observed_text"] == observed
        assert scores["matches"][0]["suggestion"] == TITLE

        episode = next(entry for entry in guide if entry["id"] == "S03E02")
        reviews = [{"episode": episode, "title_run_id": "T01", "supported": True}]
        selection = {"episode_id": episode["id"], "title_run_id": "T01", "raw_code": code["raw_code"],
                     "explanation": "Actual title and production code agree"}
        assert validate_review_selection({**selection, "raw_code": "5V05"}, reviews, [code["raw_code"]])["episode_id"] == "unresolved"
        assert validate_review_selection({**selection, "episode_id": "S03E03"}, reviews, [code["raw_code"]])["episode_id"] == "unresolved"
        verified = validate_review_selection(selection, reviews, [code["raw_code"]])
        answer = choose_evidence(verified, guide, [{"id": "T01", "text": observed, "seconds": 103}], [neighborhood],
                                 [{"episode": episode, "matches": scores["matches"]}])
        assert answer["episode_id"] == "S03E02" and answer["title"] == "The Road Home: Part I"
        assert answer["actual_title_text"] == observed and answer["observed_production_code"] == "3FX02"
        assert answer["code_neighborhood_supports_title_match"]

    asyncio.run(example())
