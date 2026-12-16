"""Analyze a VHS capture, explain the conversion plan, and run FFmpeg."""

import argparse
from collections import Counter
from glob import glob, has_magic
from pathlib import Path
import subprocess
import sys
from tqdm import tqdm

from vhs_ffmpeg_plan import (
    analyze_video,
    build_preview_command,
    cadence_sample_summary,
    format_cmd_command,
    format_powershell_command,
    plan_delivery,
)


def _sources(patterns):
    """Expand wildcard arguments while accepting literal names with brackets."""
    sources = {}
    missing = []
    for pattern in patterns:
        literal = Path(pattern)
        if literal.is_file() or not has_magic(pattern):
            matches = [literal] if literal.is_file() else []
        else:
            matches = [Path(name) for name in sorted(glob(pattern))
                       if Path(name).is_file() and "_CUSTOMER" not in Path(name).stem.upper()]
        if not matches:
            missing.append(pattern)
        for match in matches:
            sources[match.resolve()] = None
    return list(sources), missing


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
    sources, missing = _sources(args.video)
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
        code, decision, votes = _convert_one(source, args)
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


def _convert_one(source, args) -> tuple[int, tuple[str, str, str, str, str], dict[str, int]]:
    votes = {}
    try:
        with tqdm(total=100, desc=source.name, unit="%", file=sys.stderr,
                  dynamic_ncols=True, disable=None, bar_format="{desc}: {percentage:3.0f}%|{bar}| {postfix}") as bar:
            def scanning(stage, fraction):
                bar.set_postfix_str(stage, refresh=False)
                bar.update(max(0, round(fraction * 100) - bar.n))

            evidence = analyze_video(source, trace=args.trace, samples=args.samples,
                                     cadence_windows=args.cadence_windows,
                                     cadence_window_frames=args.cadence_window_frames, seed=args.seed,
                                     sample_ends=args.sample_ends, scan_progress=scanning)
        votes = evidence.cadence.window_counts
        plan = plan_delivery(source, evidence, output=args.output.resolve() if args.output else None,
                             treatment=args.treatment, dimension_multiple=args.mod, mkv=args.mkv,
                             hevc=args.hevc, cuda_cleanup=args.cuda_cleanup, snap_size=args.snap_size,
                             display_aspect=args.aspect, cq=args.cq)
    except (ValueError, OSError) as exc:
        print(f"Could not plan conversion: {exc}", file=sys.stderr)
        return 2, ("Planning failed", "", "", "", ""), votes

    output, command = plan.output, plan.command
    decision = plan.decision_summary
    print(plan.crop_report)
    print(f"\n{evidence.cadence}")
    print(cadence_sample_summary(evidence))
    for label, count in evidence.cadence.window_counts.items():
        print(f"  {count} windows: {label}")
    if detail := evidence.cadence.inconclusive_detail():
        print(f"  Inconclusive breakdown: {detail}.")
    if args.treatment != "auto":
        print(f"Manual treatment: {args.treatment}.")
    print("\n".join(plan.explanations))
    if not command:
        print("FFmpeg was not run. Review the cadence evidence and choose --treatment if appropriate.")
        return 2, decision, votes

    preview = build_preview_command(command)
    try:
        preview_display = format_cmd_command(preview)
        display = format_cmd_command(command)
        shell = "Command Prompt"
    except ValueError:
        preview_display = format_powershell_command(preview)
        display = format_powershell_command(command)
        shell = "PowerShell"
    print(f"\nFFplay preview command ({shell}):\n{preview_display}"
          f"\n\nFFmpeg command ({shell}):\n{display}", flush=True)
    if args.dry_run:
        print("Dry run. FFmpeg was not started.")
        return 0, decision, votes
    if output.exists():
        print(f"Output already exists: {output}", file=sys.stderr)
        return 2, decision, votes
    try:
        result = subprocess.run(command, check=False)
    except FileNotFoundError:
        print("FFmpeg was not found on PATH.", file=sys.stderr)
        return 127, decision, votes
    except OSError as exc:
        print(f"Could not launch FFmpeg: {exc}", file=sys.stderr)
        return 2, decision, votes
    if result.returncode:
        print(f"FFmpeg exited with status {result.returncode}.", file=sys.stderr)
    else:
        print(f"Conversion completed: {output}")
    return result.returncode, decision, votes


if __name__ == "__main__":
    raise SystemExit(main())
