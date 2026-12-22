"""Plan a subtitle-safe crop for an FFmpeg re-encode."""

import argparse
from fractions import Fraction
from pathlib import Path

from vidutils.crop import crop_plan
from vidutils.crop.crop_video import DEFAULT_CROP_END_TRIM, analyze_crop_video


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--mod", type=int, choices=(2, 8, 16), default=2)
    parser.add_argument("--x-step", type=int, default=2)
    parser.add_argument("--y-step", type=int, default=2)
    parser.add_argument("--max-restore", type=int, default=3)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--full-scan", action="store_true")
    parser.add_argument("--sample-ends", action="store_true", help="Sample across the whole clip")
    parser.add_argument("--sar", type=lambda value: Fraction(value.replace(":", "/")))
    parser.add_argument("--snap-size", action="store_true", help="Try a nearby square-pixel raster")
    args = parser.parse_args(argv)
    try:
        analysis = analyze_crop_video(args.video, seed=args.seed,
                                      sample_count=None if args.full_scan else args.samples,
                                      end_trim=0 if args.sample_ends else DEFAULT_CROP_END_TRIM)
        plan = crop_plan.plan_crop(analysis, dimension_multiple=args.mod,
                         origin_alignment=(args.x_step, args.y_step),
                         max_restore=args.max_restore,
                         sar=args.sar if args.sar is not None else crop_plan._source_sar(args.video),
                         snap_size=args.snap_size)
    except ValueError as exc:
        parser.error(str(exc))
    print(crop_plan.format_crop_plan(analysis, plan))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
