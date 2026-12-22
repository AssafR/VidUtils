"""Print FFmpeg video parameters for a crop and cadence recommendation."""

import argparse
from pathlib import Path

from vidutils.vhs import vhs_ffmpeg_plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--trace", type=Path, help="Existing cadence probe CSV from this video")
    parser.add_argument("--cadence-windows", type=int, default=12)
    parser.add_argument("--cadence-window-frames", type=int, default=51)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--sample-ends", action="store_true", help="Sample crop across the whole clip")
    parser.add_argument("--mod", type=int, choices=(2, 8, 16), default=2)
    parser.add_argument("--snap-size", action="store_true", help="Try a nearby square-pixel raster")
    parser.add_argument("--cuda-cleanup", action="store_true")
    parser.add_argument("--treatment", default="auto", choices=(
        "auto", "progressive", "fieldmatch_tff", "fieldmatch_bff", "deinterlace", "detelecine",
    ))
    args = parser.parse_args(argv)

    evidence = vhs_ffmpeg_plan.analyze_video(args.video, trace=args.trace, samples=args.samples,
                             cadence_windows=args.cadence_windows,
                             cadence_window_frames=args.cadence_window_frames, seed=args.seed,
                             sample_ends=args.sample_ends)
    if evidence.cadence_frames is not None:
        print(f"Cadence sampled {evidence.cadence_frames} frames in {evidence.cadence_windows} windows")
        if evidence.cadence_extra_windows:
            print(f"Added {evidence.cadence_extra_windows} windows to improve cadence coverage.")
    analysis, cadence = evidence.crop, evidence.cadence
    crop = vhs_ffmpeg_plan.plan_crop(analysis, dimension_multiple=args.mod, sar=evidence.sar, snap_size=args.snap_size)
    result = vhs_ffmpeg_plan.build_video_parameters(crop, cadence, treatment=args.treatment,
                                    cuda_cleanup=args.cuda_cleanup)
    print(cadence)
    print("Evidence windows:", cadence.window_counts)
    if detail := cadence.inconclusive_detail():
        print(f"Inconclusive breakdown: {detail}.")
    print(vhs_ffmpeg_plan.audio_summary(evidence.audio))
    print(vhs_ffmpeg_plan.format_crop_plan(analysis, crop, include_filter=False))
    print(result.note)
    if not result.args:
        return 2
    print(f'FFmpeg video parameters: -vf "{result.args[1]}"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
