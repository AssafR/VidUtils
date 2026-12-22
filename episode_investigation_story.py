"""Turn an Episode Finder JSON Lines investigation log into a readable story."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from urllib.parse import quote

from episode_search_story import observation_line, timestamp


def read_events(stream):
    for number, line in enumerate(stream, 1):
        if not line.strip():
            continue
        try:
            yield json.loads(line)
        except ValueError as exc:
            raise ValueError(f"Invalid JSON on log line {number}: {exc}") from exc


def video_path_from_event(event, seen=None):
    """Read the video path recorded by MCP, including a saved investigation replay."""
    payload = event["payload"]
    if event["event"] == "mcp.start":
        args = payload.get("args", [])
        if "--video" in args and args.index("--video") + 1 < len(args):
            return args[args.index("--video") + 1]
    if event["event"] == "replay.source" and payload.get("trace"):
        source = Path(payload["trace"])
        seen = set() if seen is None else seen
        try:
            source = source.resolve()
            if source in seen:
                return None
            seen.add(source)
            with source.open(encoding="utf-8-sig") as stream:
                return next((path for entry in read_events(stream)
                             if (path := video_path_from_event(entry, seen))), None)
        except (OSError, ValueError):
            return None
    return None


def tool_result(payload):
    """Unwrap MCP's JSON-as-text or structured data for display."""
    if payload.get("isError"):
        return {"error": "\n".join(block.get("text", "") for block in payload.get("content", []))
                         or payload.get("message", "Tool call failed")}
    if payload.get("structuredContent") is not None:
        return payload["structuredContent"]
    blocks = payload.get("content", [])
    if len(blocks) == 1 and blocks[0].get("type") == "text":
        try:
            return json.loads(blocks[0]["text"])
        except ValueError:
            return blocks[0]["text"]
    return payload


def describe_call(name, arguments, actor="The model"):
    if name == "scan_production_slate":
        return f"{actor} asked MCP to read the final {arguments.get('tail_seconds', 20)} seconds using English multiline OCR."
    if name == "find_transitions":
        return (f"{actor} asked MCP to find {arguments.get('kind', 'any')} transitions between "
                f"{timestamp(arguments['start'])} and {timestamp(arguments['end'])}.")
    if name == "scan_persistent_text":
        return (f"{actor} asked MCP to track and recognize persistent text between "
                f"{timestamp(arguments['start'])} and {timestamp(arguments['end'])}.")
    if name == "find_text_pattern":
        window = (f"the final {arguments['tail_seconds']} seconds" if arguments.get("tail_seconds") is not None
                  else f"{arguments.get('start')}–{arguments.get('end')} seconds")
        return f"{actor} asked MCP to find text matching `{arguments.get('pattern')}` in {window}."
    if name == "scan_around" and all(key in arguments for key in ("center", "before_seconds", "after_seconds")):
        return (f"{actor} asked MCP to scan {arguments['before_seconds']} seconds before and "
                f"{arguments['after_seconds']} seconds after {timestamp(arguments['center'])}.")
    if name == "scan_text" and all(key in arguments for key in ("start", "region", "language")):
        try:
            end = arguments.get("end")
            if end is None:
                end = arguments["start"] + arguments["duration_seconds"]
            return (f"{actor} asked MCP to scan {timestamp(arguments['start'])} to "
                    f"{timestamp(end)}, with a {arguments.get('interval', .5):g}-second interval, "
                    f"using {arguments['language']} OCR in normalized region {arguments['region']}.")
        except (KeyError, TypeError, ValueError, OverflowError):
            return f"{actor} asked MCP to scan for text with the arguments below."
    if name == "get_episode_list":
        description = f"{actor} asked MCP for the episode list."
        if arguments:
            description += " The tool takes no arguments, but extra data was supplied."
        return description
    return f"{actor} asked MCP to call `{name}`."


def describe_result(name, result):
    if isinstance(result, dict) and "error" in result:
        return f"MCP reported an error: {result['error']}"
    if name == "find_transitions" and isinstance(result, dict) and "events" in result:
        lines = [f"MCP found {result['total_matches']} candidate transitions."]
        for search in result.get("search_passes", []):
            lines.append(f"- Search interval {search['interval']:g}s, minimum ramp {search['min_duration']:g}s, "
                         f"dark brightness ≤ {search['dark_luma']:g}: {search['total_matches']} candidates.")
        for event in result["events"]:
            lines.append(f"- {event['kind']} {timestamp(event['start'])}–{timestamp(event['end'])}, "
                         f"mean brightness {event['start_luma']:.1f} → {event['end_luma']:.1f}.")
            for other in event.get("following_dark_intervals", []) + event.get("following_fade_ins", []):
                lines.append(f"  - {other['kind']} {timestamp(other['start'])}–{timestamp(other['end'])}.")
            if event.get("title_search_window"):
                start, end = event["title_search_window"]
                lines.append(f"  - Recommended title window {timestamp(start)}–{timestamp(end)}.")
        return "\n".join(lines)
    if name in ("find_landmark", "find_closing_landmark") and isinstance(result, dict) and "matches" in result:
        start, end = result["requested_window"]
        lines = [f"MCP searched {timestamp(start)} to {timestamp(end)} for `{result['reference']}` "
                 f"using the locate_breaks reference comparison (MSE threshold {result['mse_threshold']:g})."]
        if result.get("ignore_y_band") is not None:
            lines.append(f"Ignored normalized horizontal band {result['ignore_y_band']} during comparison.")
        if not result["matches"]:
            lines.append("No landmark matches were found in this range.")
        else:
            hits = []
            for match in result["matches"]:
                line = f"- {timestamp(match['seconds'])} — distance {match['distance']:.1f} (lower is better)"
                if match.get("evidence_file"):
                    line += f" [Matched frame]({quote(match['evidence_file'])})"
                hits.append(line)
            lines.append("Landmark matches:\n\n" + "\n".join(hits))
        if result.get("hit_limit_reached"):
            lines.append("The search reached its match limit.")
        return "\n\n".join(lines)
    if name in ("scan_text", "scan_around", "find_text_pattern", "scan_persistent_text", "scan_production_slate") and isinstance(result, dict) and "observations" in result:
        observations = result["observations"]
        lines = [f"MCP sampled {result['sampled_frames']} frames, made {result['ocr_calls']} OCR calls, "
                 f"and had {result['remaining_frames']} frames left in the investigation budget."]
        if "remaining_ocr_calls" in result:
            lines.append(f"The separate OCR budget had {result['remaining_ocr_calls']} calls remaining.")
        if result.get("dark_background_only"):
            lines.append("OCR was limited to frames with a predominantly black background.")
        if result.get("single_line"):
            lines.append("Used recognition-only OCR on a tightly cropped bright text line.")
        if name == "scan_production_slate" and "code_candidates" in result:
            lines.append(f"MCP found {len(result['code_candidates'])} standalone code-like strings with the configured regular expression.")
            lines.extend(f"- `{candidate['code']}` at {timestamp(candidate['seconds'])}; "
                         f"{len(candidate['source_seconds'])} distinct frames, confidence {candidate['confidence']:.0%}, "
                         f"supporting phrases: {', '.join(candidate['supporting_phrases']) or 'none'}."
                         for candidate in result["code_candidates"])
        if result.get("temporal") and not result.get("simulated"):
            lines.append("Temporal filtering was enabled for nearby samples, with raw-frame OCR as a fallback.")
        if result.get("scanned_window") != result.get("requested_window"):
            start, end = result["scanned_window"]
            lines.append(f"The actual scan was bounded to {timestamp(start)}–{timestamp(end)}.")
        if name == "find_text_pattern":
            lines.append(f"Pattern `{result['pattern']}`. Confirmed: {'yes' if result['found'] else 'no'}. "
                         f"Stopped early: {'yes' if result['stopped_early'] else 'no'}.")
            for hit in result["matches"]:
                supporting = ", ".join(hit["supporting_phrases"]) or "none"
                line = (f"- {timestamp(hit['seconds'])} — `{hit['match']}` (raw OCR: {hit['raw_text']}, "
                        f"confidence {hit['confidence']:.0%}); supporting phrases: {supporting}.")
                if hit.get("evidence_file"):
                    line += f" [Pattern OCR input]({quote(hit['evidence_file'])})"
                context = hit.get("supporting_observation") or {}
                if context.get("evidence_file"):
                    line += f" [Supporting OCR input]({quote(context['evidence_file'])})"
                lines.append(line)
        if observations:
            def describe_observation(obs):
                description = observation_line(obs)
                if obs.get("method") == "temporal":
                    times = ", ".join(timestamp(seconds) for seconds in obs.get("source_seconds", []))
                    description += f" (temporal composite from {times})"
                if obs.get("evidence_file"):
                    description += f" [OCR input]({quote(obs['evidence_file'])})"
                return description

            lines.append(f"MCP returned {len(observations)} text observations.\n\n" +
                         "\n".join(describe_observation(obs) for obs in observations))
        else:
            lines.append("No readable text was found in this window.")
        if result.get("simulated"):
            lines.append("(Simulated OCR.)")
        if result.get("evidence"):
            links = []
            for item in result["evidence"]:
                link = f"- {timestamp(item['seconds'])} ({item['method']}) [OCR input]({quote(item['file'])})"
                if item.get("composite_file"):
                    link += f" · [Full composite]({quote(item['composite_file'])})"
                links.append(link)
            lines.append("Saved OCR inputs (including unsuccessful attempts):\n\n" + "\n".join(links))
        if result.get("evidence_errors"):
            lines.append("Evidence-saving errors: " + ", ".join(result["evidence_errors"]))
        return "\n\n".join(lines)
    if name == "get_episode_list" and isinstance(result, dict) and "episodes" in result:
        lines = [f"MCP returned {len(result['episodes'])} episodes from {result['source']}.", ""]
        if "cache_hit" in result:
            lines.extend(["The guide was read from the local cache." if result["cache_hit"] else
                          "The guide was downloaded and cached locally.", ""])
        for episode in result["episodes"]:
            lines.append(f"- {episode['id']} — {episode['title']}")
            for alias in episode.get("aliases", []):
                lines.append(f"  - Alias: {json.dumps(alias, ensure_ascii=False)}")
        return "\n".join(lines)
    if name == "production_code_candidates" and isinstance(result, dict) and "candidates" in result:
        lines = [f"Code `{result['code']}` suggests season {result['nominal_season']}, approximately episode "
                 f"{result['nominal_episode']} (±{result['tolerance']}). This is advisory evidence.", ""]
        if result.get("normalized_code", result["code"]) != result["code"]:
            lines.extend([f"Interpreted OCR code as `{result['normalized_code']}` under the expected format.", ""])
        lines.extend(f"- {episode['id']} — {episode['title']}" for episode in result["candidates"])
        return "\n".join(lines)
    if name == "compare_text_suggestions" and isinstance(result, dict) and "matches" in result:
        lines = ["MCP compared the proposed translations with actual OCR variants.", "",
                 "| OCR run | Actual OCR | Suggestion | Similarity | Edit distance | Edit similarity | Character differences |",
                 "|---|---|---|---|---|---|---|"]
        for match in result["matches"]:
            changes = ", ".join(f"{change['observed'] or '∅'} → {change['suggested'] or '∅'}"
                                for change in match["differences"]) or "Exact normalized match"
            cells = [match["observation_id"], match["observed_text"], match["suggestion"],
                     f"{match['similarity']:.1%}", str(match.get("edit_distance", "—")),
                     f"{match['edit_similarity']:.1%}" if "edit_similarity" in match else "—", changes]
            lines.append("| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |")
        if result.get("suggestion_matches"):
            lines.extend(["", "Best OCR match for each suggested translation:", ""])
            lines.extend(f"- {match['suggestion']} — {match['similarity']:.1%}, {match['observation_id']}: {match['observed_text']}"
                         for match in result["suggestion_matches"])
        return "\n".join(lines)
    return "MCP returned:\n\n```json\n" + json.dumps(result, ensure_ascii=False, indent=2) + "\n```"


def render_story(events):
    """Summarize the chronological exchanges without repeating conversation history."""
    paragraphs = ["# Episode Finder investigation"]
    pending = None
    step = 0
    model_turn = 0
    planned = False
    replay = False
    seen_final = False
    first_time = last_time = None
    total_frames = total_ocr = 0
    video_path = None
    for entry in events:
        event, payload = entry["event"], entry["payload"]
        if video_path is None and event in ("mcp.start", "replay.source"):
            video_path = video_path_from_event(entry)
        last_time = datetime.fromisoformat(entry["time"])
        first_time = first_time or last_time
        if event == "mcp.start":
            if "--demo" in payload.get("args", []):
                paragraphs.append("This investigation used simulated OCR and a simulated episode guide.")
        elif event == "replay.source":
            replay = True
            paragraphs.append("The application reviewed actual observations from a saved investigation.")
        elif event == "ollama.request":
            model_turn += 1
            if model_turn == 1:
                paragraphs.append(f"Model: `{payload['model']}`")
                instructions = [message["content"] for message in payload["messages"] if message["role"] == "user"]
                paragraphs.append("## User instructions\n\n" + "\n\n".join(instructions))
                tools = [tool["function"]["name"] for tool in payload.get("tools", [])]
                paragraphs.append("Available MCP tools: " + ", ".join(f"`{name}`" for name in tools))
            # The earlier messages are resent on every request. Show only new host instructions.
            elif payload["messages"][-1]["role"] == "user":
                paragraphs.append("Host instruction: " + payload["messages"][-1]["content"])
        elif event == "ollama.response":
            message = payload["message"]
            if message.get("thinking"):
                paragraphs.append("Model's recorded reasoning:\n\n" + message["thinking"])
            if message.get("content") and (message.get("tool_calls") or replay):
                paragraphs.append("Model: " + message["content"])
        elif event == "plan":
            planned = True
            paragraphs.append("## Model's investigation plan\n\n```json\n" + json.dumps(payload, ensure_ascii=False, indent=2) + "\n```")
        elif event == "selected_transition":
            paragraphs.append(f"The application selected the actual {payload['kind']} ending at {timestamp(payload['seconds'])}.")
        elif event == "mcp.request" and payload["method"] == "tools/call":
            step += 1
            pending = payload["name"]
            arguments = payload.get("arguments", {})
            elapsed = (last_time - first_time).total_seconds()
            actor = "The host reviewing saved observations" if replay else "The host executing the model's plan" if planned else "The model" if model_turn else "The host"
            paragraphs.append(f"## Step {step} — `{pending}` (+{elapsed:.1f}s)\n\n" +
                              describe_call(pending, arguments, actor) + "\n\n" +
                              "Tool arguments: `" + json.dumps(arguments, ensure_ascii=False) + "`")
        elif event == "mcp.response" and pending:
            result = tool_result(payload)
            paragraphs.append(describe_result(pending, result))
            if pending in ("scan_text", "scan_around", "find_text_pattern", "scan_persistent_text", "scan_production_slate") and isinstance(result, dict):
                total_frames += result.get("sampled_frames", 0)
                total_ocr += result.get("ocr_calls", 0)
            pending = None
        elif event == "final":
            seen_final = True
            paragraphs.append("## Model's conclusion\n\n" + payload["answer"])
        elif event == "verification":
            seen_final = True
            paragraphs.append("## Independent verification\n\n" + payload["message"])
        elif event == "error":
            paragraphs.append(f"## Investigation error\n\n{payload['type']}: {payload['message']}")
        elif event == "selection_retry":
            paragraphs.append(f"The application retried an incomplete code selection (completion reason {payload.get('done_reason') or 'unknown'}).")
        elif event == "title_run_selection":
            paragraphs.append(f"Title-run selection at {timestamp(payload['landmark_seconds']) if payload['landmark_seconds'] is not None else 'landmark'}: "
                              f"{', '.join(payload['run_ids']) or 'none'}. {payload.get('explanation', '')}")
        elif event == "search_action":
            paragraphs.append("## Qwen's next search action\n\n" + json.dumps(payload, ensure_ascii=False))
        elif event == "search_action_arguments":
            paragraphs.append("Qwen's search arguments: " + json.dumps(payload, ensure_ascii=False))
        elif event == "search_action_rejected":
            paragraphs.append(f"The application rejected the proposed search action: {payload['reason']}")
        elif event == "search_review_fallback":
            paragraphs.append(payload["message"])
    if not seen_final:
        paragraphs.append("## Investigation incomplete\n\nThe log contains no final answer.")
    if first_time is not None:
        elapsed = (last_time - first_time).total_seconds()
        paragraphs.append(f"## Summary\n\n{step} MCP tool calls, {model_turn} model requests, "
                          f"{total_frames} sampled frames, {total_ocr} OCR calls, {elapsed:.1f} seconds elapsed.")
    if video_path:
        paragraphs.insert(1, f"**Video** `{video_path}`")
    return "\n\n".join(paragraphs)


def write_story(log, output):
    """Render an existing log to a new Markdown file."""
    with log.open(encoding="utf-8-sig") as stream:
        story = render_story(read_events(stream))
    with output.open("x", encoding="utf-8") as stream:
        print(story, file=stream)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", type=Path, help="JSONL investigation log (defaults to stdin)")
    parser.add_argument("--output", type=Path, help="Write a new Markdown report instead of printing it")
    args = parser.parse_args(argv)
    try:
        if args.log and args.output:
            write_story(args.log, args.output)
            return
        if args.log:
            with args.log.open(encoding="utf-8-sig") as stream:
                story = render_story(read_events(stream))
        else:
            story = render_story(read_events(sys.stdin))
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                print(story, file=stream)
        else:
            print(story)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Could not render investigation log: {exc}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
