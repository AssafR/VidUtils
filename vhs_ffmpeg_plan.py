"""Print FFmpeg video parameters for a crop and cadence recommendation."""

import argparse
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from crop_area_detection import CropAnalysis
from crop_plan import CropPlan, format_crop_plan, plan_crop, _source_sar
from crop_video import analyze_crop_video
from interlacing_recommendation import (
    InterlacingRecommendation,
    read_trace,
    recommend_interlacing,
)
from pal_cadence_probe import measure_sampled_windows, sample_luma_windows


MAX_EXTRA_CADENCE_ROUNDS = 3
DELIVERY_VOTES = {"leave as-is", "deinterlace candidate"}


def _mixed_delivery_votes(cadence):
    counts = cadence.window_counts
    supported = {label for label, count in counts.items() if count and label != "inconclusive"}
    if supported == DELIVERY_VOTES:
        return counts["leave as-is"], counts["deinterlace candidate"]
    return None


def _enough_delivery_votes(decisive, total):
    return decisive >= 4 and decisive * 3 >= total


def mixed_delivery_treatment(cadence: InterlacingRecommendation) -> tuple[str, str] | None:
    """Resolve progressive vs. field-rate votes for a customer copy."""
    votes = _mixed_delivery_votes(cadence)
    if votes is None:
        return None
    progressive, deinterlace = votes
    decisive = progressive + deinterlace
    if not _enough_delivery_votes(decisive, sum(cadence.window_counts.values())):
        return None
    if deinterlace * 5 >= decisive * 3:
        return ("deinterlace", f"Warning: mixed cadence. {deinterlace} of {decisive} decisive "
                "windows favor deinterlacing. Progressive sections may lose some fine detail. "
                "Review a moving scene before encoding.")
    if progressive * 5 >= decisive * 4:
        return ("progressive", f"Warning: mixed cadence. {progressive} of {decisive} decisive "
                "windows favor keeping frames as-is. Some sections may still show combing. "
                "Review a moving scene before encoding.")
    return None


def _needs_more_cadence(cadence):
    if not any(label != "inconclusive" and count for label, count in cadence.window_counts.items()):
        return True
    votes = _mixed_delivery_votes(cadence)
    return votes is not None and not _enough_delivery_votes(sum(votes), sum(cadence.window_counts.values()))


@dataclass(frozen=True)
class VideoAnalysis:
    crop: CropAnalysis
    cadence: InterlacingRecommendation
    cadence_frames: int | None
    cadence_windows: int | None
    sar: Fraction | None
    cadence_extra_windows: int = 0
    source_fps: float | None = None


def analyze_video(path, *, trace=None, samples=100, cadence_windows=12,
                  cadence_window_frames=51, seed=0) -> VideoAnalysis:
    """Collect reusable crop and cadence evidence for the same source."""
    if trace is not None:
        cadence = recommend_interlacing(read_trace(trace))
        frames = windows_count = None
        extra_windows = 0
        fps = None
    else:
        fps, windows = sample_luma_windows(path, count=cadence_windows,
                                           length=cadence_window_frames, seed=seed)
        rows = list(measure_sampled_windows(windows, fps=fps))
        cadence = recommend_interlacing(rows)
        frames = sum(len(frames) for _, frames in windows)
        windows_count = len(windows)
        sampled_ranges = [(start, start + len(frames)) for start, frames in windows]
        del windows
        extra_windows = 0
        for retry in range(1, MAX_EXTRA_CADENCE_ROUNDS + 1):
            if not _needs_more_cadence(cadence):
                break
            fps, extra = sample_luma_windows(path, count=cadence_windows,
                                             length=cadence_window_frames, seed=seed + retry,
                                             exclude=sampled_ranges)
            if not extra:
                break
            sampled_ranges.extend((start, start + len(frames)) for start, frames in extra)
            rows.extend(measure_sampled_windows(extra, fps=fps))
            rows.sort(key=lambda row: row["frame"])
            cadence = recommend_interlacing(rows)
            frames += sum(len(frames) for _, frames in extra)
            windows_count += len(extra)
            extra_windows += len(extra)
    crop = analyze_crop_video(path, sample_count=samples, seed=seed)
    return VideoAnalysis(crop, cadence, frames, windows_count, _source_sar(path),
                         extra_windows, fps)


@dataclass(frozen=True)
class VideoParameters:
    filters: tuple[str, ...]
    note: str
    doubles_frame_rate: bool = False

    @property
    def args(self) -> tuple[str, ...]:
        return ("-vf", ",".join(self.filters)) if self.filters else ()


def customer_output_path(source: Path, video: VideoParameters,
                         source_fps: float | None = None, *, mkv: bool = False) -> Path:
    suffix = "_CUSTOMER"
    if video.doubles_frame_rate:
        if source_fps and source_fps > 0:
            rate = f"{source_fps * 2:.3f}".rstrip("0").rstrip(".")
            suffix += f"_{rate}p"
        else:
            suffix += "_field_rate"
    return source.with_name(source.stem + suffix + (".mkv" if mkv else ".mp4"))


def build_encode_command(source: Path, output: Path, video: VideoParameters, *,
                         hevc: bool = False) -> tuple[str, ...]:
    """Build a preview-only command using the customer NVENC settings."""
    if not video.args:
        return ()
    if source.resolve() == output.resolve():
        raise ValueError("The output must differ from the source.")
    if output.suffix.lower() not in (".mp4", ".mkv"):
        raise ValueError("Choose an .mp4 or .mkv output.")
    mux = ("-movflags", "+faststart") if output.suffix.lower() == ".mp4" else ()
    codec, profile, cq = ("hevc_nvenc", "main", "25") if hevc else ("h264_nvenc", "high", "23")
    return (
        "ffmpeg", "-hide_banner", "-n", "-i", str(source),
        "-map", "0:v:0", "-map", "0:a:0?", *video.args,
        "-c:v", codec, "-preset", "p6", "-tune", "hq", "-rc", "vbr",
        "-cq", cq, "-b:v", "0", "-profile:v", profile,
        "-af", "aformat=channel_layouts=mono,loudnorm=I=-16:TP=-1.5:LRA=11:dual_mono=true",
        "-c:a", "aac", "-b:a", "80k", "-ar", "48000", *mux, str(output),
    )


def format_powershell_command(args: tuple[str, ...]) -> str:
    """Quote a generated command for pasting into PowerShell."""
    if not args:
        return ""
    return args[0] + " " + " ".join("'" + arg.replace("'", "''") + "'" for arg in args[1:])


def format_cmd_command(args: tuple[str, ...]) -> str:
    """Quote for interactive cmd.exe using its default expansion settings."""
    if not args:
        return ""
    if any(any(char in arg for char in ('"', "%", "!", "\r", "\n")) for arg in args):
        raise ValueError("This path or argument needs PowerShell quoting. Select PowerShell.")
    return args[0] + " " + " ".join(f'"{arg}"' for arg in args[1:])


def build_video_parameters(
    crop: CropPlan, cadence: InterlacingRecommendation, *,
    treatment: str = "auto", cuda_cleanup: bool = False,
) -> VideoParameters:
    """Build a filter chain, or return an empty plan when review is required."""
    delivery = mixed_delivery_treatment(cadence)
    if treatment == "auto":
        treatment = delivery[0] if delivery else cadence.kind
    treatments = {
        "progressive": (("setfield=prog",), "Retain the input frame rate."),
        "fieldmatch_tff": (("fieldmatch=order=tff:combmatch=full",),
                           "Field matching retains the input frame rate. Check for residual combing."),
        "fieldmatch_bff": (("fieldmatch=order=bff:combmatch=full",),
                           "Field matching retains the input frame rate. Check for residual combing."),
        "deinterlace": (("bwdif=mode=send_field:parity=auto:deint=all",),
                        "Output one frame per field (50p from 25 interlaced frames/s)."),
        "detelecine": (("fieldmatch=order=auto:combmatch=full",
                        "bwdif=mode=send_frame:parity=auto:deint=interlaced",
                        "decimate=cycle=5"),
                       "For verified constant-rate hard 3:2 only. "
                       "Removes one frame per five (29.97 fps becomes 23.976 fps)."),
    }
    if treatment not in treatments:
        return VideoParameters((), "Review required before generating an encode filter.")
    cadence_filters, note = treatments[treatment]
    if delivery and treatment == delivery[0]:
        note += " " + delivery[1]
    filters = (*cadence_filters, crop.ffmpeg_filter)
    if cuda_cleanup:
        filters += ("format=nv12", "hwupload_cuda",
                    "bilateral_cuda=window_size=3:sigmaS=1.5:sigmaR=15")
    return VideoParameters(filters, note, doubles_frame_rate=treatment == "deinterlace")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--trace", type=Path, help="Existing cadence probe CSV from this video")
    parser.add_argument("--cadence-windows", type=int, default=12)
    parser.add_argument("--cadence-window-frames", type=int, default=51)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--mod", type=int, choices=(2, 8, 16), default=2)
    parser.add_argument("--cuda-cleanup", action="store_true")
    parser.add_argument("--treatment", default="auto", choices=(
        "auto", "progressive", "fieldmatch_tff", "fieldmatch_bff", "deinterlace", "detelecine",
    ))
    args = parser.parse_args(argv)

    evidence = analyze_video(args.video, trace=args.trace, samples=args.samples,
                             cadence_windows=args.cadence_windows,
                             cadence_window_frames=args.cadence_window_frames, seed=args.seed)
    if evidence.cadence_frames is not None:
        print(f"Cadence sampled {evidence.cadence_frames} frames in {evidence.cadence_windows} windows")
        if evidence.cadence_extra_windows:
            print(f"Added {evidence.cadence_extra_windows} windows to improve cadence coverage.")
    analysis, cadence = evidence.crop, evidence.cadence
    crop = plan_crop(analysis, dimension_multiple=args.mod, sar=evidence.sar)
    result = build_video_parameters(crop, cadence, treatment=args.treatment,
                                    cuda_cleanup=args.cuda_cleanup)
    print(cadence)
    print("Evidence windows:", cadence.window_counts)
    print(format_crop_plan(analysis, crop, include_filter=False))
    print(result.note)
    if not result.args:
        return 2
    print(f'FFmpeg video parameters: -vf "{result.args[1]}"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
