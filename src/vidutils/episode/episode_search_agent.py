"""An evidence-driven search agent for locating episode titles.

The model chooses a single next action, the application validates that action,
and MCP executes it. Each new model request receives the accumulated search
state, including actual candidate landmarks and compact OCR observations.
Episode identification is a separate review stage.
"""

import asyncio
import json

from vidutils.episode.episode_agent import ollama_chat
from vidutils.episode.episode_candidate_review import text_runs
from vidutils.core.time_utils import parse_duration


REGIONS = {
    "full_frame": [0, 0, 1, 1],
    "upper_third": [0, 0, 1, 1 / 3],
    "middle_third": [0, 1 / 3, 1, 2 / 3],
    "bottom_third": [0, 2 / 3, 1, 1],
    "main_picture": [.125, .125, .875, .66],
}
REGION = {"enum": list(REGIONS)}
OCR_MODES = ("multiline_temporal", "multiline_raw", "single_line_focused", "persistent_single")


SEARCH_PROMPT = """Choose one next action to locate the actual episode title. The application executes it through MCP and returns the observed results.

Actions:
- find_fades: choose start/end seconds within the allowed fade window. Prioritize a promising short interval. Use relaxed=true for short or imperfect fades if needed; region defaults to the planned fade region.
- scan_title: choose an existing landmark_id. Optionally choose start/end within its title_search_window, region, interval and OCR mode. The default is the full recommended window with ordinary temporal multiline OCR. Use multiline_raw for independent frames, and single_line_focused or persistent_single only for an expected single-line title.
- review: request episode comparison once actual plausible title OCR has been collected.
- unresolved: stop if reasonable search options are exhausted.

Inspect the previous searches and their actual observations before each decision. A series name alone, dialogue or credits is a distractor. If a result is incomplete or garbled, refine the OCR or try another landmark or time window. Titles can appear slightly before, during or after a fade. Avoid repeating identical searches. You are choosing search actions only; do not identify the episode. Return an action name and a brief reason. The application will ask for its numerical arguments separately.
"""


async def ask_action_task(args, trace, prompt, evidence, properties):
    """Use a small schema in which every requested field is required."""
    request = {"model": args.model, "messages": [{"role": "system", "content": prompt},
               {"role": "user", "content": json.dumps(evidence, ensure_ascii=False)}],
               "format": {"type": "object", "properties": properties, "required": list(properties)},
               "stream": False, "think": False, "options": {"temperature": 0, "num_predict": 1024, "num_ctx": 16384}}
    trace.record("ollama.request", request)
    response = await asyncio.to_thread(ollama_chat, args.url, request)
    trace.record("ollama.response", response)
    answer = json.loads(response["message"]["content"])
    if not isinstance(answer, dict) or any(field not in answer for field in properties):
        raise ValueError("The action response omitted required fields: " + ", ".join(properties))
    return answer


async def search_title_as_agent(args, trace, call, fade, title, max_actions=12, remaining_ocr_calls=240):
    """Observe, decide, validate and execute until Qwen requests a title review."""
    landmarks = {}
    searched = []
    scans = []
    selected_landmarks = set()
    errors = []
    pending_landmarks = set()
    explicitly_unresolved = False

    for _ in range(max_actions):
        available = [] if pending_landmarks else ["find_fades"]
        if landmarks and remaining_ocr_calls > 0:
            available.append("scan_title")
        if any(scan["ocr_runs"] for scan in scans):
            available.append("review")
        if (searched or errors) and not pending_landmarks:
            available.append("unresolved")
        state = {"description": args.instructions, "allowed_fade_window": [fade["start"], fade["end"]],
                 "title_language": title["language"], "suggested_title_region": title["region"],
                 "previous_fade_searches": searched, "actual_landmarks": list(landmarks.values()),
                 "previous_title_scans": scans, "remaining_ocr_calls": remaining_ocr_calls,
                 "recent_errors": errors[-2:], "landmarks_waiting_for_title_ocr": sorted(pending_landmarks)}
        # Validate model output before invoking MCP. Invalid actions become feedback
        # in the next request, rather than silently changing the model's chosen action.
        try:
            action = await ask_action_task(args, trace, SEARCH_PROMPT, state,
                                           {"action": {"enum": available}, "explanation": {"type": "string"}})
            name = action["action"]
            if name not in available:
                raise ValueError("Action is unavailable in the current search state")
            trace.record("search_action", action)
            if name == "review":
                if any(scan["ocr_runs"] for scan in scans):
                    return
                raise ValueError("Collect actual title OCR before requesting a review")
            if name == "unresolved":
                explicitly_unresolved = True
                break

            if name == "find_fades":
                parameters_answer = await ask_action_task(args, trace,
                    "Provide the chosen absolute start and end as timestamp strings in MM:SS or HH:MM:SS. Copy the time range directly; "
                    "the application converts the strings into seconds. Choose a screen region and whether a relaxed fast-fade search is appropriate. Use the planned region unless refinement is needed. "
                    "Return every required field.", {"decision": action, "state": state},
                    {"start_time": {"type": "string"}, "end_time": {"type": "string"}, "region": REGION, "relaxed": {"type": "boolean"}})
                trace.record("search_action_arguments", {"action": name, **parameters_answer})
                try:
                    start, end = parse_duration(parameters_answer["start_time"]), parse_duration(parameters_answer["end_time"])
                except Exception as exc:
                    raise ValueError("Invalid fade timestamp format") from exc
                if not fade["start"] <= start < end <= fade["end"]:
                    raise ValueError("Fade search is outside the requested time window")
                region = REGIONS[parameters_answer["region"]]
                parameters = {"start": start, "end": end, "region": region,
                              "kind": "fade_out", "near_black": True}
                if parameters_answer["relaxed"]:
                    parameters.update(interval=.04, min_duration=.12, dark_luma=25)
                if any(search["parameters"] == parameters for search in searched):
                    raise ValueError("Identical fade window already searched")
                result = await call("find_transitions", parameters)
                found = []
                for event in result["events"]:
                    # Adjacent search windows can rediscover the same physical fade.
                    previous = next((key for key, item in landmarks.items()
                                     if abs(item["start"] - event["start"]) < .2), None)
                    key = previous or f"F{len(landmarks) + 1:02d}"
                    if previous is None:
                        landmarks[key] = {"id": key, **event}
                        pending_landmarks.add(key)
                    found.append(key)
                searched.append({"parameters": parameters, "landmark_ids": found,
                                 "search_passes": result.get("search_passes", [])})
                continue

            if name == "scan_title":
                parameters_answer = await ask_action_task(args, trace,
                    "Choose one actual landmark_id, region, sampling interval and OCR mode. Use empty start_time and end_time strings to scan the "
                    "entire recommended title_search_window. Only provide timestamp strings (seconds or MM:SS) if previous results justify a narrower search. "
                    "Use multiline_temporal for unknown layouts. Return every required field.", {"decision": action, "state": state},
                    {"landmark_id": {"enum": sorted(pending_landmarks) if pending_landmarks else list(landmarks)},
                     "start_time": {"type": "string"}, "end_time": {"type": "string"},
                     "region": REGION, "interval": {"enum": [.25, .5, 1]}, "ocr_mode": {"enum": list(OCR_MODES)}})
                trace.record("search_action_arguments", {"action": name, **parameters_answer})
                if pending_landmarks and parameters_answer["landmark_id"] not in pending_landmarks:
                    raise ValueError("Investigate a newly detected landmark before starting another fade search")
                landmark = landmarks[parameters_answer["landmark_id"]]
                left, right = landmark["title_search_window"]
                try:
                    start = parse_duration(parameters_answer["start_time"]) if parameters_answer["start_time"] else left
                    end = parse_duration(parameters_answer["end_time"]) if parameters_answer["end_time"] else right
                except Exception as exc:
                    raise ValueError("Invalid title timestamp format") from exc
                if not left <= start < end <= right or end - start > 30:
                    raise ValueError("Title OCR must use a bounded interval within the selected landmark's title_search_window")
                if remaining_ocr_calls <= 0:
                    raise ValueError("OCR budget exhausted")
                region = REGIONS[parameters_answer["region"]]
                mode = parameters_answer["ocr_mode"]
                if mode not in OCR_MODES:
                    raise ValueError("Unknown OCR mode")
                interval = parameters_answer["interval"]
                if interval not in (.25, .5, 1):
                    raise ValueError("Invalid title sampling interval")
                parameters = {"start": start, "end": end, "region": region,
                              "language": title["language"], "interval": interval}
                tool = "scan_persistent_text" if mode == "persistent_single" else "scan_text"
                if tool == "scan_text":
                    parameters.update(temporal=mode != "multiline_raw", single_line=mode == "single_line_focused",
                                      focus_line=mode == "single_line_focused")
                if any(scan["parameters"] == parameters and scan["tool"] == tool for scan in scans):
                    raise ValueError("Identical title scan already executed")
                if landmark["id"] not in selected_landmarks:
                    trace.record("selected_transition", {**landmark, "seconds": landmark["end"]})
                    selected_landmarks.add(landmark["id"])
                result = await call(tool, parameters)
                remaining_ocr_calls = result.get("remaining_ocr_calls", remaining_ocr_calls)
                # Keep full raw OCR in the MCP log. Give the controller compact
                # same-frame text groups, so its next decision has a bounded context.
                observations = [{"seconds": observation["seconds"],
                    "text": " ".join(line["text"] for line in observation["lines"]),
                    "confidence": min(line["confidence"] for line in observation["lines"]),
                    "language": title["language"]}
                    for observation in result["observations"] if observation["lines"]]
                summaries = text_runs(observations, landmark["end"], title["language"])
                summaries = sorted(summaries, key=lambda run: (-run["count"], -run["confidence"]))[:12]
                scans.append({"landmark_id": landmark["id"], "tool": tool, "parameters": parameters,
                              "ocr_runs": summaries})
                pending_landmarks.clear()
                continue

            raise ValueError("Unknown search action")
        except (ValueError, KeyError, TypeError) as exc:
            errors.append(str(exc))
            trace.record("search_action_rejected", {"reason": str(exc)})
            if len(errors) >= 3 and len(set(errors[-3:])) == 1:
                break

    if not explicitly_unresolved and any(scan["ocr_runs"] for scan in scans):
        trace.record("search_review_fallback", {"message": "The search loop stopped making progress. Review the already collected OCR evidence."})
        return
    raise ValueError("Qwen ended its title search without requesting an evidence review")
