"""Copy video at every resolution change, starting each part on a keyframe."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import av

from vidutils.vhs.mixed_video import scan, split


def report_segments(report):
    """Print planned or published parts and return the shared damage status."""
    for run in report["segments"]:
        action = "Wrote" if run.written else "Planned"
        if run.copy_start_seconds is None:
            print(f"Skipped {run.path}  [{run.start}, {run.end})  no usable keyframe", file=sys.stderr)
        else:
            print(f"{action} {run.path}  [{run.start + run.skipped_frames}, {run.end})  "
                  f"{run.frames - run.skipped_frames} frames  "
                  f"{run.copy_start_seconds:.6f}–{run.end_seconds:.6f} s")
            if run.skipped_frames:
                print(f"  Skipped {run.skipped_frames} frames before the first keyframe.", file=sys.stderr)
        for warning in run.warnings:
            print(f"  {warning}", file=sys.stderr)
    if report["audio_decode_errors"]:
        print(f'{report["audio_decode_errors"]} audio decode errors. {report["first_audio_error"]}',
              file=sys.stderr)
    if report["decode_errors"]:
        print(f'{report["decode_errors"]} video decode errors. {report["first_error"]}', file=sys.stderr)
    if report["decode_errors"] or report["audio_decode_errors"] or any(
            r.corrupt or r.skipped_frames for r in report["segments"]):
        return 1
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output-dir", type=Path, help="Default: next to the source")
    parser.add_argument("--prefix", help="Replace the source stem in output filenames")
    parser.add_argument("--dry-run", "--analysis-only", action="store_true",
                        help="List the cuts without writing media")
    parser.add_argument("--report", type=Path, help="Create a new JSON report")
    parser.add_argument("--no-progress", action="store_true", help="Hide the live progress bar on stderr")
    args = parser.parse_args(argv)
    try:
        if args.report and args.report.exists():
            raise FileExistsError(str(args.report))
        if args.report and args.report.suffix.lower() != ".json":
            raise ValueError("Choose a .json report path")
        process = scan if args.dry_run else split
        report = process(args.source, output_dir=args.output_dir, prefix=args.prefix,
                         progress=not args.no_progress)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("x", encoding="utf-8") as file:
                json.dump(report, file, default=asdict, indent=2, ensure_ascii=False)
                file.write("\n")
        return report_segments(report)
    except (OSError, ValueError, av.error.FFmpegError) as exc:
        print(f"Could not segment {args.source}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
