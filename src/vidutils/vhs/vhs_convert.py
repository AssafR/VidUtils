"""Analyze a VHS capture, explain the conversion plan, and run FFmpeg."""

from glob import glob, has_magic
from pathlib import Path
import subprocess
import sys
from tqdm import tqdm

from vidutils.vhs.vhs_ffmpeg_plan import (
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
