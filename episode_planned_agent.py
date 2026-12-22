"""Run a fade-and-production-code investigation planned by a local Ollama model."""

import argparse
import asyncio
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from episode_agent import Trace, ollama_chat
from episode_candidate_review import review
from episode_search_agent import REGION, REGIONS, search_title_as_agent
from episode_investigation_story import tool_result, write_story


PLAN_STEPS = {
    "fade": (
        "Extract ONLY the time window in which to look for the fade. 'First N minutes' means start=0 and end=N*60 seconds. "
        "Measure the whole picture unless the operator specifically gives a different region for the fade. Ignore the title and closing-code locations.",
        {"start": {"type": "integer", "minimum": 0, "maximum": 600},
         "end": {"type": "integer", "minimum": 1, "maximum": 600}, "region": REGION}),
    "title": (
        "Extract ONLY the OCR language and screen region for the episode title, and how many seconds to search after the fade. "
        "Use 5–10 seconds when the description says closely after. Choose the screen-region label; never use pixels.",
        {"language": {"enum": ["en", "he"]}, "region": REGION, "after_seconds": {"type": "integer", "minimum": 1, "maximum": 60}}),
    "production": (
        "Extract ONLY the example production code and the number of seconds at the end of the entire video in which to look for it. "
        "For 'last N seconds', tail_seconds=N, not the absolute timestamp. The code example is a format, not the episode. "
        "If no code position is given choose full_frame. supporting_text must contain only words explicitly described as visible on the slate, otherwise an empty list.",
        {"example_code": {"type": "string"}, "tail_seconds": {"type": "integer", "minimum": 1, "maximum": 120},
         "region": REGION, "supporting_text": {"type": "array", "items": {"type": "string"}, "maxItems": 5}}),
}

DISCOVERY_STEPS = {**PLAN_STEPS, "fade": (
    "Extract ONLY the outer allowed time window for the fade search. 'First N minutes' means start=0 and end=N*60. "
    "Ignore suggested priority subwindows within that range; the search agent will choose their order. "
    "Measure the whole picture unless the operator specifically gives a different region for the fade.", PLAN_STEPS["fade"][1]), "production": (
    "Extract ONLY the number of seconds at the end of the entire video in which to look for a production slate, "
    "and the slate region. Previous production-code examples are flexible references, so do not extract a fixed code format. "
    "Use full_frame if no code position is specified.",
    {"tail_seconds": {"type": "integer", "minimum": 1, "maximum": 120}, "region": REGION})}


def validate_plan_step(name, step):
    if step.get("region") not in REGIONS:
        raise ValueError("Choose a region label from the schema")
    if name == "fade" and not 0 <= step["start"] < step["end"] <= 600:
        raise ValueError("The fade window must be ordered, at most 600 seconds")
    if name == "title" and not 1 <= step["after_seconds"] <= 60:
        raise ValueError("The title search duration must be 1–60 seconds")
    if name == "production":
        if not 1 <= step["tail_seconds"] <= 120:
            raise ValueError("tail_seconds is a duration of 1–120 seconds, not an absolute timestamp")
        if "example_code" in step:
            production_pattern(step["example_code"])
    return {**step, "region": REGIONS[step["region"]]}


def production_pattern(example_code):
    """Interpret only the given example's format, leaving the episode suffix variable."""
    if not re.fullmatch(r"[A-Za-z0-9]*[A-Za-z]\d{2}", example_code):
        raise ValueError("Expected an alphanumeric code example ending in two episode digits")
    # Common prefix OCR confusions are allowed; the recognizer's actual text is retained.
    alternatives = {"5": "[5S]", "S": "[5S]", "0": "[0O]", "O": "[0O]", "1": "[1I]", "I": "[1I]"}
    prefix = "".join(alternatives.get(char, re.escape(char)) for char in example_code[:-2].upper())
    return r"\b" + prefix + r"[0-9IOSZ]{2}\b"


async def code_selection_task(trace, args, prompt, evidence, field, allowed):
    """Run one bounded code-selection task with a validated answer and a retry."""
    schema = {"type": "object", "properties": {field: {"enum": allowed}, "explanation": {"type": "string"}},
              "required": [field, "explanation"]}
    for think, budget in ((False, 1024), (True, 4096)):
        request = {"model": args.model, "messages": [{"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(evidence, ensure_ascii=False)}], "format": schema,
            "stream": False, "think": think, "options": {"temperature": 0, "num_predict": budget, "num_ctx": 8192}}
        trace.record("ollama.request", request)
        response = await asyncio.to_thread(ollama_chat, args.url, request)
        trace.record("ollama.response", response)
        try:
            selection = json.loads(response["message"]["content"])
            if selection[field] not in allowed:
                raise ValueError(f"Selection is not an allowed {field}")
            return selection
        except (ValueError, KeyError, TypeError) as exc:
            trace.record("selection_retry", {"reason": str(exc), "done_reason": response.get("done_reason")})
    raise ValueError(f"Qwen did not return a valid {field} selection after two requests")


async def select_production_code(trace, args, options):
    """Select a raw OCR candidate and separately interpret its numbering convention."""
    allowed = [candidate["code"] for candidate in options] + ["unresolved"]
    hints = [line.strip() for line in args.instructions.splitlines()
             if "code" in line.casefold() and ("example" in line.casefold() or "reference" in line.casefold())]
    selection = await code_selection_task(trace, args,
        "Select one actual standalone production-code candidate. Use OCR confidence, repeated frames and nearby copyright text. "
        "Return exactly one observed code or unresolved. Past code formats are flexible references. Do not interpret the episode or season yet.",
        {"format_hints": hints, "candidates": options}, "raw_code", allowed)
    if selection["raw_code"] == "unresolved":
        return {**selection, "season_override": None}
    interpretation = await code_selection_task(trace, args,
        "Interpret the numbering convention of this one observed production code. The final two characters may identify an approximate episode number. "
        "If the leading digit may encode the season, select null to retain it, even if the filename season hint differs. "
        "Select the supplied season hint as season_override only if a different numbering convention makes the prefix unrelated to season. "
        "Past code examples are flexible references. Do not identify the episode.",
        {"raw_code": selection["raw_code"], "season_hint": args.season, "format_hints": hints},
        "season_override", [None, args.season])
    return {**selection, "season_override": interpretation["season_override"],
            "interpretation": interpretation["explanation"]}


async def acquire(args, log):
    discovery = getattr(args, "discover_production", False)
    server_args = [str(Path(__file__).with_name("episode_mcp.py")), "--video", str(args.video.resolve()),
                   "--guide", args.guide, "--extractor", str(args.extractor.resolve()),
                   "--evidence-dir", str((args.output / "evidence").resolve())]
    if not discovery:
        server_args += ["--season", str(args.season)]
    with log.open("x", encoding="utf-8") as stream:
        trace = Trace(stream)
        trace.record("mcp.start", {"command": sys.executable, "args": server_args})
        async with stdio_client(StdioServerParameters(command=sys.executable, args=server_args)) as streams:
            async with ClientSession(*streams) as session:
                trace.record("mcp.request", {"method": "initialize"})
                initialized = await session.initialize()
                trace.record("mcp.response", initialized.model_dump(mode="json", by_alias=True))

                async def call(name, arguments):
                    trace.record("mcp.request", {"method": "tools/call", "name": name, "arguments": arguments})
                    response = await session.call_tool(name, arguments)
                    payload = response.model_dump(mode="json", by_alias=True, exclude_none=True)
                    trace.record("mcp.response", payload)
                    value = tool_result(payload)
                    if response.isError:
                        raise ValueError(f"{name}: {value}")
                    return value

                await call("get_video_info", {})
                plan = {}
                for name, (instruction, properties) in (DISCOVERY_STEPS if discovery else PLAN_STEPS).items():
                    messages = [{"role": "system", "content": instruction + " Return only the requested JSON. Do not identify an episode."},
                                {"role": "user", "content": args.instructions}]
                    for attempt in range(3):
                        request = {"model": args.model, "messages": messages, "format": {"type": "object", "properties": properties,
                                   "required": list(properties)}, "stream": False, "think": True,
                                   "options": {"temperature": 0, "num_predict": 2048, "num_ctx": 8192}}
                        trace.record("ollama.request", request)
                        response = await asyncio.to_thread(ollama_chat, args.url, request)
                        trace.record("ollama.response", response)
                        try:
                            plan[name] = validate_plan_step(name, json.loads(response["message"]["content"]))
                            break
                        except (ValueError, KeyError, TypeError) as exc:
                            messages.append({"role": "user", "content": f"The previous plan was invalid: {exc}. Extract this clue again from the original description."})
                    else:
                        raise ValueError(f"Could not obtain valid {name} plan from the model")
                trace.record("plan", plan)
                print("Qwen plan:", json.dumps(plan, ensure_ascii=False), flush=True)
                fade, title, production = plan["fade"], plan["title"], plan["production"]
                await call("get_episode_list", {})
                if discovery:
                    code = None
                    for dark_only in (True, False):
                        slate = await call("scan_production_slate", {"tail_seconds": production["tail_seconds"],
                            "region": production["region"], "dark_background_only": dark_only})
                        options = slate["code_candidates"][:12]
                        if not options:
                            continue
                        selection = await select_production_code(trace, args, options)
                        code = next((candidate for candidate in options if candidate["code"] == selection["raw_code"]), None)
                        if code is not None:
                            plan["selected_code"] = {**code, "season_override": selection["season_override"],
                                                     "numbering_interpretation": selection["interpretation"]}
                            arguments = {"code": code["code"], "allow_ocr_substitutions": True, "tolerance": 2}
                            if selection["season_override"] is not None:
                                arguments["season_override"] = selection["season_override"]
                            candidates = await call("production_code_candidates", arguments)
                            if candidates["candidates"]:
                                trace.record("selected_production_code", plan["selected_code"])
                                break
                            code = None
                    if code is None:
                        raise ValueError("Qwen did not select a supported production-code candidate")
                else:
                    pattern = production_pattern(production["example_code"])
                    code_args = {"pattern": pattern, "tail_seconds": production["tail_seconds"],
                        "region": production["region"], "language": "en", "interval": .25,
                        "supporting_text": production["supporting_text"], "minimum_confirmations": 1}
                    first_region = [.15, .2, .85, .7] if production["region"] == REGIONS["full_frame"] else production["region"]
                    code = await call("find_text_pattern", {**code_args, "region": first_region, "dark_background_only": True})
                    if not code["found"] and first_region != production["region"]:
                        code = await call("find_text_pattern", {**code_args, "dark_background_only": True})
                    if not code["found"]:
                        code = await call("find_text_pattern", code_args)
                    if not code["found"]:
                        raise ValueError("No production-code pattern was confirmed in the actual recording tail")
                if discovery:
                    await search_title_as_agent(args, trace, call, fade, title,
                                                remaining_ocr_calls=slate["remaining_ocr_calls"])
                    trace.record("verification", {"message": "Qwen selected search actions from actual MCP results. Independent candidate review follows."})
                    return plan
                transitions = await call("find_transitions", {"start": fade["start"], "end": fade["end"],
                    "region": fade["region"], "kind": "fade_out", "near_black": True})
                if not transitions["events"]:
                    raise ValueError("No fade-out to near-black was detected in the requested window")
                # Probe ranked candidates rather than depending on an episode-specific timestamp.
                for event in transitions["events"][:3]:
                    trace.record("selected_transition", {**event, "seconds": event["end"]})
                    scan = await call("scan_persistent_text", {"start": event["end"],
                        "end": event["end"] + title["after_seconds"], "region": title["region"],
                        "language": title["language"], "interval": .2})
                    if not scan["observations"]:
                        scan = await call("scan_around", {"center": event["end"], "before_seconds": 0,
                            "after_seconds": title["after_seconds"], "region": title["region"], "language": title["language"],
                            "interval": .25, "dark_background_only": False, "single_line": title["language"] == "he",
                            "focus_line": title["language"] == "he", "temporal": True})
                    if scan["observations"]:
                        break
                trace.record("verification", {"message": "The application executed Qwen's plan using actual MCP evidence. Independent candidate review follows."})
    return plan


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
        plan = asyncio.run(acquire(args, log))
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
            write_story(log, args.output / "story.md")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
