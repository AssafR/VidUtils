"""Investigate an episode with a local Ollama model and an MCP subprocess."""

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from episode_investigation_story import write_story


SYSTEM_PROMPT = """# Goal
Identify the episode from actual video evidence and the supplied episode guide. Use MCP for video analysis and text comparison. Use your reasoning to interpret the observations and make the decision.

## 1. Prepare the investigation
- Call get_episode_list before the first search; MCP supplies the guide even when its entries do not appear in the user's description. Read the user's description and identify each requested evidence source.
- Treat the title, production slate and any other described signals as separate searches. Collect each applicable signal, even if another is missing. When a closing-code clue is available, investigate it before spending many OCR calls on competing title locations.
- Times are absolute seconds from the video start. Use bounded search windows and respect the remaining frame and OCR budgets.
- Filenames are hints. Examples in the description are search guidance. Only actual MCP observations count as video evidence.

## 2. Collect episode-title evidence
Locate the relevant time window:
- If the user supplies a reference image, use find_landmark. Choose masks independently for each reference image.
- If the user describes a fade-out, fade-in or dark interval, use find_transitions. Measure the whole picture or main picture; the OCR region is a separate setting. For a fade-out to almost black, request kind="fade_out" and near_black=true. Its default adaptive retry can detect fast fades and less-than-perfect black endpoints.
- Treat a fade-out and subsequent fade-in as landmarks for a title search in their vicinity. The title may appear slightly before the fade-out, during either fade, or shortly after it. Use the returned title_search_window as the start/end for OCR; it covers the transition and nearby frames. Preserve timing offsets given explicitly by the user.
- Prefer sustained fades followed by darkness and a fade-in. If a candidate misses, try another candidate or refine the window. If default fade candidates all fail, try interval=0.04, min_duration=0.12 and dark_luma=25. Continue with the next unsearched interval before repeating an already scanned interval at the same settings.

Read the text in the described language and position:
- Unless the user specifies a narrower horizontal range, search the full width. The middle third is region=[0,0.333,1,0.667] and the bottom third is region=[0,0.667,1,1]. Refine the crop after finding a candidate.
- Use ordinary multiline OCR for multiple lines, unknown layouts, or two-line titles containing a part or episode number. Preserve all relevant lines on the same source frame. Keep focus_line=false for such layouts.
- For a short, single-line Hebrew title, try single_line=true. Use focus_line=true if background objects or edges cause garbled OCR; compare with unfocused OCR if inconclusive.
- For titles superimposed on images, use dark_background_only=false. Temporal filtering is normally enabled. Disable it for independent raw-frame verification when needed.
- Default sampling interval is 0.5 seconds. Use 0.25 seconds for narrow verification scans. Confirm a plausible title on nearby distinct frames and record the exact OCR text and timestamps.

## 3. Collect production-slate evidence (if described)
- The slate uses English multiline OCR, independently of the title language. When the code format is unknown or previous examples are flexible references, use scan_production_slate with tail_seconds. It returns standalone code-like OCR candidates, timestamps and nearby credit text.
- When the user specifies a recognizable pattern, use find_text_pattern with language="en". Include any stated supporting phrases. Use variable digits for an example code suffix. For a search in the final N seconds of the entire video, use tail_seconds=N without start/end.
- Inspect actual OCR candidates and their context. If no code is found on dark frames, try an unrestricted pass or refine the region, interval or pattern. Never report a code from the description or guess one from a filename.
- Use production_code_candidates for an observed code under the stated numbering convention. Consider plausible OCR letter/digit substitutions and the possibility of an airing-order offset. Use season_override if the user supplies a season independently of the code prefix.

## 4. Compare the evidence with the episode guide
- Shortlist nearby episodes using the observed production number when available. Treat this as an approximate clue. Use the supplied episode guide and the actual title evidence together.
- Translate the suspected Hebrew title into English and compare its meaning with the guide entries, including possible idiomatic translations, names and OCR spelling errors.
- Independently generate several translations from each candidate English guide title into Hebrew (or the observed title language), including literal, idiomatic and transliterated variants where appropriate.
- Use compare_text_suggestions to compare those proposed translations with the actual OCR variants. Evaluate edit distance, differing characters and semantic meaning. Similarity is a supporting clue; a short title may have a low similarity after a single character error. Translation quality also varies.
- Distinguish episode titles from dialogue and credits. Identify agreement or conflicts between the title, production code, guide and any other collected signals.

## 5. Conclude the investigation
- Call get_episode_list if you have not called it yet. Check that the selected episode number and title belong to the same returned guide entry and that every claimed OCR observation actually came from MCP. Do not invent a show, guide entry, or episode ID.
- Return matched when the evidence supports a specific episode, otherwise return unresolved. Include episode ID, guide title, actual title OCR and timestamp, actual production code and timestamp if found, and a brief explanation of how the evidence supports or conflicts with the conclusion.
- Report missing evidence explicitly. Complete the applicable MCP searches before concluding, within the available budgets.
"""

DEMO_PROMPT = "Look for an English episode title in the middle of the screen between 60 and 120 seconds. Start with 60-89 seconds, then continue if necessary. Confirm the title with multiple frames."
INVESTIGATIONS_DIR = Path(__file__).resolve().parent / "investigations"


class Trace:
    def __init__(self, stream):
        self.stream = stream

    def record(self, event, payload):
        print(json.dumps({"time": datetime.now(timezone.utc).isoformat(), "event": event,
                          "payload": payload}, ensure_ascii=False), file=self.stream, flush=True)


def ollama_chat(url, request):
    http_request = Request(url.rstrip("/") + "/api/chat", data=json.dumps(request).encode("utf-8"),
                           headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(http_request, timeout=300) as response:
        return json.load(response)


async def investigate(session, chat, model, user_prompt, trace, max_tool_calls=12, think=False):
    """Discover tools, send them to Ollama, and return tool results until it answers."""
    trace.record("mcp.request", {"method": "tools/list"})
    listing = await session.list_tools()
    trace.record("mcp.response", listing.model_dump(mode="json", by_alias=True))
    tools = [{"type": "function", "function": {"name": tool.name, "description": tool.description,
                                                "parameters": tool.inputSchema}} for tool in listing.tools]
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}]
    calls = 0
    while True:
        request = {"model": model, "messages": messages, "stream": False, "think": think,
                   "tools": tools if calls < max_tool_calls else [],
                   "options": {"temperature": 0, "num_predict": 4096 if think else 1024,
                               "num_ctx": 32768}}
        trace.record("ollama.request", request)
        response = await asyncio.to_thread(chat, request)
        trace.record("ollama.response", response)
        message = response["message"]
        messages.append(message)
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            answer = message.get("content", "").strip() or "Unresolved: model returned no final answer."
            break
        if calls >= max_tool_calls:
            answer = "Unresolved: tool-call budget exhausted."
            break
        for call in tool_calls:
            function = call["function"]
            name, arguments = function["name"], function["arguments"]
            if calls >= max_tool_calls:
                result = {"isError": True, "message": "Tool-call budget exhausted"}
            else:
                calls += 1
                trace.record("mcp.request", {"method": "tools/call", "name": name, "arguments": arguments})
                reply = await session.call_tool(name, arguments)
                result = reply.model_dump(mode="json", by_alias=True, exclude_none=True)
                trace.record("mcp.response", result)
            # Preserve the complete MCP result in the trace, but avoid duplicate text/structured content.
            content = result.get("structuredContent") if not result.get("isError") else None
            if content is None:
                blocks = result.get("content", [])
                if not result.get("isError") and len(blocks) == 1 and blocks[0].get("type") == "text":
                    try:
                        content = json.loads(blocks[0]["text"])
                    except ValueError:
                        content = blocks[0]["text"]
                else:
                    content = result
            if isinstance(content, dict) and "observations" in content:
                # Complete saved-image metadata remains in the communication trace.
                content = {key: value for key, value in content.items() if key != "evidence"}
                if name == "find_text_pattern":
                    content.pop("observations", None)
                if name == "scan_production_slate" and content.get("code_candidates"):
                    content.pop("observations", None)
                    content["total_code_candidates"] = len(content["code_candidates"])
                    content["code_candidates"] = content["code_candidates"][:12]
            messages.append({"role": "tool", "tool_name": name,
                             "content": json.dumps(content, ensure_ascii=False)})
        if calls >= max_tool_calls:
            messages.append({"role": "user", "content": "Tool-call budget exhausted. Give your final answer now."})
    trace.record("final", {"answer": answer, "tool_calls": calls})
    return answer


async def run(args, trace):
    server_args = [str(Path(__file__).with_name("episode_mcp.py"))]
    if args.demo:
        server_args.append("--demo")
        prompt = "Simulated video: demo.mkv\n" + (args.instructions or DEMO_PROMPT)
    else:
        guide = args.guide if "://" in args.guide else str(Path(args.guide).resolve())
        server_args += ["--video", str(args.video.resolve()), "--guide", guide,
                        "--extractor", str(args.extractor.resolve()), "--device", args.device]
        if args.season is not None:
            server_args += ["--season", str(args.season)]
        if args.refresh_guide:
            server_args.append("--refresh-guide")
        if args.evidence_dir is not None:
            server_args += ["--evidence-dir", str(args.evidence_dir.resolve())]
        if args.reference is not None:
            server_args += ["--reference", str(args.reference.resolve())]
        if args.closing_reference is not None:
            server_args += ["--closing-reference", str(args.closing_reference.resolve())]
        prompt = f"Video filename: {args.video.name}\nEpisode guide: {args.guide}\n{args.instructions}"
        if args.season is not None:
            prompt += f"\nSeason: {args.season}"
        if args.reference is not None:
            prompt += f"\nReference landmark image: {args.reference.name}"
        if args.closing_reference is not None:
            prompt += f"\nClosing reference image: {args.closing_reference.name}"
    parameters = StdioServerParameters(command=sys.executable, args=server_args)
    trace.record("mcp.start", {"command": parameters.command, "args": parameters.args})
    async with stdio_client(parameters) as (read, write):
        async with ClientSession(read, write) as session:
            trace.record("mcp.request", {"method": "initialize"})
            initialized = await session.initialize()
            trace.record("mcp.response", initialized.model_dump(mode="json", by_alias=True))
            if not args.demo:
                trace.record("mcp.request", {"method": "tools/call", "name": "get_video_info", "arguments": {}})
                metadata = await session.call_tool("get_video_info", {})
                result = metadata.model_dump(mode="json", by_alias=True, exclude_none=True)
                trace.record("mcp.response", result)
                if not metadata.isError:
                    details = result.get("structuredContent")
                    if details is None:
                        details = json.loads(result["content"][0]["text"])
                    prompt += f"\nActual duration of the entire video: {details['duration_seconds']:.3f} seconds. Frame dimensions: {details['width']} × {details['height']}."
            return await investigate(session, lambda request: ollama_chat(args.url, request),
                                     args.model, prompt, trace, args.max_tool_calls, args.think)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Use explicit simulated OCR and guide data")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--guide", help="Local JSON file or epguides show URL")
    parser.add_argument("--season", type=int, help="Limit the episode guide to this season")
    parser.add_argument("--refresh-guide", action="store_true", help="Refresh the cached epguides page")
    parser.add_argument("--extractor", type=Path)
    parser.add_argument("--reference", type=Path, help="Optional reference frame for landmark matching")
    parser.add_argument("--closing-reference", type=Path, help="Optional reference frame for tail landmark matching")
    parser.add_argument("--device", choices=("cpu", "gpu:0"), default="cpu")
    parser.add_argument("--instructions")
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--think", action=argparse.BooleanOptionalAction, default=False,
                        help="Enable model reasoning with a larger response budget")
    parser.add_argument("--url", default="http://localhost:11434")
    parser.add_argument("--max-tool-calls", type=int, default=12)
    parser.add_argument("--log", type=Path, help="Override the default investigation log path")
    parser.add_argument("--save-evidence", action=argparse.BooleanOptionalAction, default=True,
                        help="Save OCR input images (default: enabled)")
    args = parser.parse_args(argv)
    if not args.demo and not all((args.video, args.guide, args.extractor, args.instructions)):
        parser.error("provide --video, --guide, --extractor and --instructions, or --demo")
    if args.max_tool_calls < 1:
        parser.error("--max-tool-calls must be positive")
    if args.season is not None and args.season < 1:
        parser.error("--season must be positive")
    if args.log is None:
        folder = INVESTIGATIONS_DIR / datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
        folder.mkdir(parents=True)
        args.log = folder / "trace.jsonl"
        story_path = folder / "story.md"
        evidence_dir = folder / "evidence"
    else:
        story_path = args.log.with_suffix(".md")
        if story_path == args.log:
            story_path = args.log.with_name(args.log.name + ".story.md")
        evidence_dir = args.log.parent / (args.log.stem + "-evidence")
    args.evidence_dir = evidence_dir if args.save_evidence and not args.demo else None
    stream = args.log.open("x", encoding="utf-8")
    try:
        with stream:
            trace = Trace(stream)
            print(f"Communication log: {args.log.resolve()}", flush=True)
            try:
                print(asyncio.run(run(args, trace)))
            except (Exception, KeyboardInterrupt) as exc:
                trace.record("error", {"type": type(exc).__name__, "message": str(exc)})
                raise
    finally:
        try:
            write_story(args.log, story_path)
            print(f"Investigation story: {story_path.resolve()}", flush=True)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"Could not write investigation story: {exc}", file=sys.stderr)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
