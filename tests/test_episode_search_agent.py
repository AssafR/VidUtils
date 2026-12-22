"""Exercise the search controller without a video or a running model."""

import asyncio
import io
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp")

from vidutils.episode.episode_agent import Trace
import vidutils.episode.episode_search_agent as episode_search_agent


def test_search_agent_chooses_next_window_from_actual_results(monkeypatch):
    requests = []
    calls = []

    def chat(url, request):
        evidence = json.loads(request["messages"][-1]["content"])
        state = evidence.get("state", evidence)
        requests.append(evidence)
        if len(requests) == 1:
            decision = {"action": "find_fades", "explanation": "Likely opening window"}
        elif len(requests) == 2:
            assert set(request["format"]["required"]) == {"start_time", "end_time", "region", "relaxed"}
            decision = {"start_time": "03:00", "end_time": "06:00", "region": "full_frame", "relaxed": False}
        elif len(requests) == 3:
            assert state["previous_fade_searches"][0]["landmark_ids"] == []
            decision = {"action": "find_fades", "explanation": "Earlier unsearched window"}
        elif len(requests) == 4:
            decision = {"start_time": "00:00", "end_time": "03:10", "region": "full_frame", "relaxed": False}
        elif len(requests) == 5:
            assert state["actual_landmarks"][0]["id"] == "F01"
            assert request["format"]["properties"]["action"]["enum"] == ["scan_title"]
            decision = {"action": "scan_title", "explanation": "Actual landmark"}
        elif len(requests) == 6:
            assert "landmark_id" in request["format"]["required"]
            decision = {"landmark_id": "F01", "start_time": "", "end_time": "", "region": "bottom_third",
                        "interval": .5, "ocr_mode": "multiline_temporal"}
        else:
            assert state["previous_title_scans"][0]["ocr_runs"][0]["text"] == "טקס הסיום חלק א"
            decision = {"action": "review", "explanation": "Plausible two-line title"}
        return {"message": {"content": json.dumps(decision)}}

    async def call(name, parameters):
        calls.append((name, parameters))
        if name == "find_transitions":
            events = [] if parameters["start"] == 180 else [{"kind": "fade_out", "start": 100, "end": 101,
                "title_search_window": [95, 108]}]
            return {"events": events}
        return {"remaining_ocr_calls": 235, "observations": [{"seconds": 102, "lines": [
            {"text": "טקס הסיום", "confidence": .9}, {"text": "חלק א", "confidence": .8}]}]}

    monkeypatch.setattr(episode_search_agent, "ollama_chat", chat)
    stream = io.StringIO()
    args = SimpleNamespace(model="test", url="local", instructions="Find a fade near the beginning")
    fade = {"start": 0, "end": 480, "region": [0, 0, 1, 1]}
    title = {"language": "he", "region": [0, 2 / 3, 1, 1]}
    asyncio.run(episode_search_agent.search_title_as_agent(args, Trace(stream), call, fade, title))
    assert [name for name, _ in calls] == ["find_transitions", "find_transitions", "scan_text"]
    assert calls[0][1]["start"] == 180 and calls[0][1]["end"] == 360
    assert calls[2][1]["start"] == 95 and calls[2][1]["end"] == 108
    assert calls[2][1]["language"] == "he" and not calls[2][1]["single_line"]
    assert len(requests) == 7
    assert "selected_transition" in stream.getvalue()


def test_search_agent_rejects_invalid_window_before_calling_mcp(monkeypatch):
    requests = []

    def chat(url, request):
        evidence = json.loads(request["messages"][-1]["content"])
        state = evidence.get("state", evidence)
        requests.append(evidence)
        if len(requests) == 1:
            action = {"action": "find_fades", "explanation": "Find fades"}
        elif len(requests) == 2:
            action = {"start_time": "00:00", "end_time": "15:00", "region": "full_frame", "relaxed": False}
        else:
            assert state["recent_errors"] == ["Fade search is outside the requested time window"]
            action = {"action": "unresolved", "explanation": "Stop"}
        return {"message": {"content": json.dumps(action)}}

    async def call(name, parameters):
        pytest.fail("Invalid action must not reach MCP")

    monkeypatch.setattr(episode_search_agent, "ollama_chat", chat)
    args = SimpleNamespace(model="test", url="local", instructions="Find a fade")
    fade = {"start": 0, "end": 480, "region": [0, 0, 1, 1]}
    title = {"language": "he", "region": [0, 2 / 3, 1, 1]}
    with pytest.raises(ValueError, match="without requesting an evidence review"):
        asyncio.run(episode_search_agent.search_title_as_agent(args, Trace(io.StringIO()), call, fade, title))


def test_search_agent_hands_existing_ocr_to_review_after_repeated_duplicates(monkeypatch):
    requests = []
    calls = []

    def chat(url, request):
        requests.append(request)
        fields = request["format"]["properties"]
        if "action" in fields:
            answer = {"action": "find_fades" if len(requests) == 1 else "scan_title", "explanation": "Search"}
        elif "landmark_id" in fields:
            answer = {"landmark_id": "F01", "start_time": "", "end_time": "", "region": "bottom_third",
                      "interval": .5, "ocr_mode": "multiline_temporal"}
        else:
            answer = {"start_time": "03:00", "end_time": "06:00", "region": "full_frame", "relaxed": True}
        return {"message": {"content": json.dumps(answer)}}

    async def call(name, parameters):
        calls.append(name)
        if name == "find_transitions":
            return {"events": [{"kind": "fade_out", "start": 200, "end": 201, "title_search_window": [195, 210]}]}
        return {"remaining_ocr_calls": 225, "observations": [{"seconds": 202, "lines": [
            {"text": "טקס הסיום", "confidence": .9}]}]}

    monkeypatch.setattr(episode_search_agent, "ollama_chat", chat)
    args = SimpleNamespace(model="test", url="local", instructions="Find a fade")
    fade = {"start": 0, "end": 480, "region": [0, 0, 1, 1]}
    title = {"language": "he", "region": [0, 2 / 3, 1, 1]}
    stream = io.StringIO()
    asyncio.run(episode_search_agent.search_title_as_agent(args, Trace(stream), call, fade, title))
    assert calls == ["find_transitions", "scan_text"]
    assert "search_review_fallback" in stream.getvalue()
