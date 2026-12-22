"""Analyze a VHS capture, explain the conversion plan, and run FFmpeg."""

import argparse
import sys
from collections import Counter
from pathlib import Path

from vidutils.vhs import vhs_convert


def main(argv=None, *, review_defaults=False) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", nargs="+", help="Video path or quoted wildcard pattern")
    parser.add_argument("--output", type=Path, help="Override the generated output path")
    container = parser.add_mutually_exclusive_group()
    container.add_argument("--mkv", action="store_true", help="Use MKV instead of MP4")
    container.add_argument("--mp4", "--no-mkv", dest="mkv", action="store_false",
                           help="Use MP4 instead of MKV")
    codec = parser.add_mutually_exclusive_group()
    codec.add_argument("--265", dest="hevc", action="store_true", help="Use HEVC NVENC")
    codec.add_argument("--264", "--no-265", dest="hevc", action="store_false", help="Use H.264 NVENC")
    parser.add_argument("--cq", type=int, choices=range(1, 52), metavar="1-51")
    parser.add_argument("--cuda-cleanup", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--mod", type=int, choices=(2, 8, 16), default=2)
    parser.add_argument("--snap-size", action=argparse.BooleanOptionalAction, default=False,
                        help="Try a nearby square-pixel raster")
    parser.add_argument("--aspect", help="Display ratio, e.g. 16:9, 11:5, or suggested")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--sample-ends", action="store_true", help="Sample crop across the whole clip")
    parser.add_argument("--cadence-windows", type=int, default=12)
    parser.add_argument("--cadence-window-frames", type=int, default=51)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trace", type=Path, help="Reuse a cadence CSV from this same source")
    parser.add_argument("--treatment", default="auto", choices=(
        "auto", "progressive", "fieldmatch_tff", "fieldmatch_bff", "deinterlace", "detelecine",
    ))
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument("--dry-run", action="store_true", help="Print the plan without running FFmpeg")
    execution.add_argument("--encode", dest="dry_run", action="store_false", help="Run FFmpeg")
    parser.set_defaults(mkv=review_defaults, hevc=review_defaults, dry_run=review_defaults)
    args = parser.parse_args(argv)
    sources, missing = vhs_convert._sources(args.video)
    if not sources:
        parser.error("No source files matched: " + ", ".join(missing))
    if len(sources) != 1 and (args.output or args.trace):
        parser.error("--output and --trace require exactly one input file")
    if args.mkv and args.output and args.output.suffix.lower() != ".mkv":
        parser.error("--mkv requires an .mkv output path")
    if args.cq is None and review_defaults and args.hevc:
        args.cq = 26
    for pattern in missing:
        print(f"No source files matched: {pattern}", file=sys.stderr)
    status = 2 if missing else 0
    failed = 0
    rows = []
    batch_votes = Counter()
    for index, source in enumerate(sources, 1):
        print(f"\n{'-' * 72}\n[{index}/{len(sources)}] {source}", flush=True)
        code, decision, votes = vhs_convert._convert_one(source, args)
        rows.append((decision, code))
        batch_votes.update(votes)
        if code:
            failed += 1
            status = status or code
    if len(sources) > 1:
        print(f"\nBatch finished. {len(sources) - failed} succeeded, {failed} need attention.")
        name_counts = Counter(source.name for source in sources)
        names = [str(source) if name_counts[source.name] > 1 else source.name for source in sources]
        table = [("File", "Video", "Audio", "Size", "Crop (L/R/T/B)", "DAR", "Status")]
        table.extend((name, *decision, f"exit {code}" if code else "")
                     for name, (decision, code) in zip(names, rows))
        widths = [max(map(len, column)) for column in zip(*table)]
        table.insert(1, tuple("-" * width for width in widths))
        print()
        for row in table:
            print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())
        vote_labels = ("leave as-is", "deinterlace candidate", "inconclusive")
        other_labels = sorted(batch_votes.keys() - set(vote_labels))
        totals = ", ".join(f"{batch_votes[label]} {label}" for label in (*vote_labels, *other_labels))
        print(f"Combined cadence votes ({batch_votes.total()} windows): {totals}.")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
