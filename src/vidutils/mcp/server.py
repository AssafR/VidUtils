"""Construct the VidUtils MCP server and register the investigation tools."""

from mcp.server.fastmcp import FastMCP

from vidutils.mcp.tools.episode import register_episode_tools


def make_server(video=None, guide=None, extractor=None, device="cpu", demo=False, season=None,
                refresh_guide=False, evidence_dir=None, reference=None, closing_reference=None):
    """Create an independent Episode Finder MCP session."""
    server = FastMCP("Episode Finder")
    register_episode_tools(
        server,
        video=video,
        guide=guide,
        extractor=extractor,
        device=device,
        demo=demo,
        season=season,
        refresh_guide=refresh_guide,
        evidence_dir=evidence_dir,
        reference=reference,
        closing_reference=closing_reference,
    )
    return server
