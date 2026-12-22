"""Run the Episode Finder search controller against a simulated MCP session."""

from types import SimpleNamespace

from vidutils.episode.episode_agent import Trace
from vidutils.episode.episode_investigation_story import write_story
from vidutils.episode.episode_search_agent import search_title_as_agent
from vidutils.mcp.tools.lesson import BOTTOM, SCENARIOS, call_lesson_tool, make_lesson_server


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
