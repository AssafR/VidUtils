"""Read-only MCP tools for one Episode Finder investigation."""

import argparse
import sys
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path

from vidutils.episode import episode_mcp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--guide", help="Local JSON file or epguides show URL")
    parser.add_argument("--season", type=int)
    parser.add_argument("--refresh-guide", action="store_true")
    parser.add_argument("--extractor", type=Path)
    parser.add_argument("--device", choices=("cpu", "gpu:0"), default="cpu")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--evidence-dir", type=Path, help="Save actual OCR inputs to this directory")
    parser.add_argument("--reference", type=Path, help="Optional reference frame for landmark matching")
    parser.add_argument("--closing-reference", type=Path, help="Optional reference frame for tail landmark matching")
    args = parser.parse_args()
    if not args.demo and not all((args.video, args.guide, args.extractor)):
        parser.error("provide --video, --guide and --extractor, or --demo")
    if not args.demo and find_spec("paddle") is not None:
        # Like NumPy/OpenCV, the Windows Paddle native runtime needs to be
        # initialized before the MCP stdio event loop starts its threads.
        with redirect_stdout(sys.stderr):
            import paddle
    episode_mcp.make_server(args.video, args.guide, args.extractor, args.device, args.demo,
                args.season, args.refresh_guide, args.evidence_dir, args.reference,
                args.closing_reference).run(transport="stdio")


if __name__ == "__main__":
    raise SystemExit(main())
