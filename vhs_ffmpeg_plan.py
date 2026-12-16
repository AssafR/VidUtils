"""Print FFmpeg video parameters for a crop and cadence recommendation."""

import argparse
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

from crop_area_detection import CropAnalysis
from audio_channel_analysis import AudioAnalysis, analyze_audio
from crop_plan import CropPlan, format_crop_plan, plan_crop, _source_sar
from crop_video import DEFAULT_CROP_END_TRIM, analyze_crop_video
from interlacing_recommendation import (
    InterlacingRecommendation,
    LOW_MOTION,
    read_trace,
    recommend_interlacing,
)
from pal_cadence_probe import measure_sampled_windows, sample_luma_windows


MAX_EXTRA_CADENCE_ROUNDS = 3
DISPLAY_ASPECT_PRESETS = {
    "4:3": "4:3", "1.66:1": "5:3", "16:9": "16:9", "1.85:1": "37:20",
    "2.00:1": "2:1", "2.20:1 (11:5)": "11:5", "2.21:1": "221:100",
    "2.35:1": "47:20", "2.39:1": "239:100", "2.40:1": "12:5",
}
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
    supported = sum(bool(count) for label, count in cadence.window_counts.items()
                    if label != "inconclusive")
    if supported == 0:
        return True
    return supported > 1 and mixed_delivery_treatment(cadence) is None


@dataclass(frozen=True)
class VideoAnalysis:
    crop: CropAnalysis
    cadence: InterlacingRecommendation
    cadence_frames: int | None
    cadence_windows: int | None
    sar: Fraction | None
    cadence_extra_windows: int = 0
    source_fps: float | None = None
    audio: AudioAnalysis = AudioAnalysis(None, None, "inconclusive")
    cadence_replaced_windows: int = 0


def analyze_video(path, *, trace=None, samples=100, cadence_windows=12,
                  cadence_window_frames=51, seed=0, sample_ends=False,
                  progress=None, scan_progress=None) -> VideoAnalysis:
    """Collect reusable crop and cadence evidence for the same source."""
    def stage(label, low, high):
        if progress is not None:
            progress(label)
        if scan_progress is None:
            return None
        scan_progress(label, low)
        return lambda done, total: scan_progress(label, low + (high - low) * min(done / total, 1))

    cadence_progress = stage(
        "Reading cadence trace" if trace is not None else "Sampling video cadence", 0, .25)
    replaced_windows = 0
    if trace is not None:
        cadence = recommend_interlacing(read_trace(trace))
        frames = windows_count = None
        extra_windows = 0
        fps = None
    else:
        fps, windows = sample_luma_windows(path, count=cadence_windows,
                                           length=cadence_window_frames, seed=seed,
                                           progress=cadence_progress)
        rows = list(measure_sampled_windows(windows, fps=fps))
        cadence = recommend_interlacing(rows)
        frames = sum(len(frames) for _, frames in windows)
        windows_count = len(windows)
        sampled_ranges = [(start, start + len(frames)) for start, frames in windows]
        del windows
        extra_windows = 0
        for retry in range(1, MAX_EXTRA_CADENCE_ROUNDS + 1):
            low_motion = cadence.inconclusive_reasons.get(LOW_MOTION, 0)
            need_more_votes = _needs_more_cadence(cadence)
            if not need_more_votes and not low_motion:
                break
            previous_moving = sum(cadence.window_counts.values()) - low_motion
            step = .20 / MAX_EXTRA_CADENCE_ROUNDS
            retry_progress = stage(f"Sampling extra cadence windows ({retry} of {MAX_EXTRA_CADENCE_ROUNDS})",
                                   .25 + (retry - 1) * step, .25 + retry * step)
            count = cadence_windows if need_more_votes else min(low_motion, cadence_windows)
            fps, extra = sample_luma_windows(path, count=count,
                                             length=cadence_window_frames, seed=seed + retry,
                                             exclude=sampled_ranges, progress=retry_progress)
            if not extra:
                break
            sampled_ranges.extend((start, start + len(frames)) for start, frames in extra)
            rows.extend(measure_sampled_windows(extra, fps=fps))
            rows.sort(key=lambda row: row["frame"])
            cadence = recommend_interlacing(rows)
            reasons = cadence.inconclusive_reasons.copy()
            votes = cadence.window_counts.copy()
            raw_low_motion = reasons.get(LOW_MOTION, 0)
            new_moving = max(0, sum(votes.values()) - raw_low_motion - previous_moving)
            replaced_windows = min(raw_low_motion, replaced_windows + min(low_motion, new_moving))
            if replaced_windows:
                reasons[LOW_MOTION] -= replaced_windows
                votes["inconclusive"] -= replaced_windows
                if not reasons[LOW_MOTION]:
                    del reasons[LOW_MOTION]
                if not votes["inconclusive"]:
                    del votes["inconclusive"]
                cadence = replace(cadence, window_counts=votes, inconclusive_reasons=reasons)
            frames += sum(len(frames) for _, frames in extra)
            windows_count += len(extra)
            extra_windows += len(extra)
    crop_progress = stage("Measuring crop and subtitle boundaries", .45, .90)
    crop = analyze_crop_video(path, sample_count=samples, seed=seed,
                              end_trim=0 if sample_ends else DEFAULT_CROP_END_TRIM,
                              progress=crop_progress)
    sar = _source_sar(path)
    audio_progress = stage("Checking audio channels", .90, .99)
    audio = analyze_audio(path, progress=audio_progress)
    if scan_progress is not None:
        scan_progress("Analysis complete", 1)
    return VideoAnalysis(crop, cadence, frames, windows_count, sar, extra_windows, fps, audio,
                         cadence_replaced_windows=replaced_windows)


@dataclass(frozen=True)
class VideoParameters:
    filters: tuple[str, ...]
    note: str
    doubles_frame_rate: bool = False
    treatment: str | None = None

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
                         hevc: bool = False, display_aspect: str | None = None,
                         audio: AudioAnalysis = AudioAnalysis(None, None, "inconclusive"),
                         cq: int | None = None) -> tuple[str, ...]:
    """Build a preview-only command using the customer NVENC settings."""
    if not video.args:
        return ()
    if source.resolve() == output.resolve():
        raise ValueError("The output must differ from the source.")
    if output.suffix.lower() not in (".mp4", ".mkv"):
        raise ValueError("Choose an .mp4 or .mkv output.")
    mux = ("-movflags", "+faststart") if output.suffix.lower() == ".mp4" else ()
    aspect = ("-aspect", display_aspect) if display_aspect else ()
    codec, profile = ("hevc_nvenc", "main") if hevc else ("h264_nvenc", "high")
    quality = cq if cq is not None else (25 if hevc else 23)
    if not 1 <= quality <= 51:
        raise ValueError("CQ must be between 1 and 51.")
    audio_map = ("-map", "0:a:0?") if audio.action != "none" else ()
    loudnorm = "loudnorm=I=-16:TP=-1.5:LRA=11:dual_mono=true"
    mono_encode = ("-c:a", "aac", "-ac:a", "1", "-b:a", "80k", "-ar", "48000")
    audio_args = {
        "none": (),
        "copy": ("-c:a", "copy"),
        "aac": ("-c:a", "aac", "-b:a", f"{max(192, 96 * (audio.channels or 2))}k"),
        "mono": ("-af", f"aformat=channel_layouts=mono,{loudnorm}", *mono_encode),
        "mono_left": ("-af", f"pan=mono|c0=c0,{loudnorm}", *mono_encode),
        "mono_right": ("-af", f"pan=mono|c0=c1,{loudnorm}", *mono_encode),
    }[audio.action]
    return (
        "ffmpeg", "-hide_banner", "-n", "-i", str(source),
        "-map", "0:v:0", *audio_map, *video.args,
        "-c:v", codec, "-preset", "p7", "-tune", "hq", "-rc", "vbr",
        "-cq", str(quality), "-b:v", "0", "-profile:v", profile, *aspect,
        *audio_args, *mux, str(output),
    )


def format_powershell_command(args: tuple[str, ...]) -> str:
    """Quote a generated command for pasting into PowerShell."""
    if not args:
        return ""
    return args[0] + " " + " ".join("'" + arg.replace("'", "''") + "'" for arg in args[1:])


def build_preview_command(encode: tuple[str, ...]) -> tuple[str, ...]:
    """Translate a delivery command into an FFplay command without encoding."""
    if not encode:
        return ()
    filters = encode[encode.index("-vf") + 1]
    if "hwupload_cuda" in filters:
        filters += ",hwdownload,format=nv12"
    if "-aspect" in encode:
        ratio = encode[encode.index("-aspect") + 1].replace(":", "/")
        filters += f",setdar={ratio}"
    audio = ("-ast", "a:0") if "0:a:0?" in encode else ("-an",)
    if "-af" in encode:
        audio += ("-af", encode[encode.index("-af") + 1])
    return ("ffplay", "-hide_banner", "-autoexit", "-sn", "-vst", "v:0",
            "-vf", filters, *audio, "-i", encode[encode.index("-i") + 1])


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
    residual_deinterlace = "bwdif=mode=send_frame:parity=auto:deint=interlaced"
    fieldmatch_note = ("Field matching retains the input frame rate. "
                       "BWDIF handles frames still marked as interlaced.")
    treatments = {
        "progressive": (("setfield=prog",), "Retain the input frame rate."),
        "fieldmatch_tff": (("fieldmatch=order=tff:combmatch=full", residual_deinterlace),
                           fieldmatch_note),
        "fieldmatch_bff": (("fieldmatch=order=bff:combmatch=full", residual_deinterlace),
                           fieldmatch_note),
        "deinterlace": (("bwdif=mode=send_field:parity=auto:deint=all",),
                        "Output one frame per field (50p from 25 interlaced frames/s)."),
        "detelecine": (("fieldmatch=order=auto:combmatch=full",
                        residual_deinterlace,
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
    return VideoParameters(filters, note, doubles_frame_rate=treatment == "deinterlace",
                           treatment=treatment)


@dataclass(frozen=True)
class DeliveryPlan:
    crop_report: str
    output: Path
    command: tuple[str, ...]
    explanations: tuple[str, ...]
    aspect_suggestion: str
    decision_summary: tuple[str, str, str, str, str]


def cadence_sample_summary(evidence: VideoAnalysis) -> str:
    if evidence.cadence_frames is None:
        return "Cadence evidence loaded from an existing trace."
    summary = (f"Cadence sample: {evidence.cadence_frames} frames in "
               f"{evidence.cadence_windows} consecutive windows.")
    if evidence.cadence_extra_windows:
        summary += f" Added {evidence.cadence_extra_windows} windows to improve coverage."
    if evidence.cadence_replaced_windows:
        summary += f" Replaced {evidence.cadence_replaced_windows} low-motion windows in the vote counts."
    return summary


def audio_summary(audio: AudioAnalysis) -> str:
    if audio.action == "none":
        return "Audio: no audio stream found."
    source = f"{audio.codec or 'unknown codec'}, {audio.channels or 'unknown'} channel(s)"
    if audio.result == "mono":
        decision = "effectively mono; normalize and encode one-channel AAC at 80 kb/s"
    elif audio.result == "one_active_channel":
        channel = "right" if audio.active_channel == 1 else "left"
        decision = (f"only the {channel} channel carries audible signal; "
                    "use it and normalize to one-channel AAC at 80 kb/s")
    elif audio.result == "mono_with_bleed":
        channel = "right" if audio.active_channel == 1 else "left"
        decision = (f"likely mono with channel bleed ({audio.bleed_support}/{audio.checked_windows} "
                    f"strong windows, {audio.bleed_compatible}/{audio.checked_windows} compatible; "
                    "minimum strong-window correlation "
                    f"{audio.aligned_correlation:.3f}); use the louder {channel} channel "
                    "and normalize to one-channel AAC at 80 kb/s")
        if audio.dominant_windows:
            decision = (f"dominant-channel fallback: {channel} was at least 15 dB louder in "
                        f"{audio.dominant_windows}/{audio.checked_windows} windows; {decision}")
    elif audio.result == "near_mono":
        lag = audio.delay_samples
        later = "right" if lag > 0 else "left"
        decision = (f"likely mono with timing offset ({later} channel lags by {abs(lag)} samples; "
                    f"minimum aligned correlation {audio.aligned_correlation:.3f}); "
                    "use the left channel and normalize to one-channel AAC at 80 kb/s")
    else:
        decision = "mono not confirmed; " if audio.result == "inconclusive" else "distinct channels; "
        decision += "copy AAC unchanged" if audio.action == "copy" else "encode AAC without downmixing"
    sampled = f" ({audio.checked_windows} audible windows)" if audio.checked_windows else ""
    return f"Audio: {source}{sampled}. {decision[0].upper() + decision[1:]}."


def plan_delivery(source: Path, evidence: VideoAnalysis, *, output: Path | None = None,
                  treatment: str = "auto", dimension_multiple: int = 2, mkv: bool = False,
                  hevc: bool = False, cuda_cleanup: bool = False,
                  snap_size: bool = False, cq: int | None = None,
                  display_aspect: str | None = None) -> DeliveryPlan:
    """Build one customer delivery plan for both the desktop and CLI wrappers."""
    crop = plan_crop(evidence.crop, dimension_multiple=dimension_multiple, sar=evidence.sar,
                     snap_size=snap_size)
    video = build_video_parameters(crop, evidence.cadence, treatment=treatment,
                                   cuda_cleanup=cuda_cleanup)
    if output is None:
        output = customer_output_path(source, video, evidence.source_fps, mkv=mkv)
    estimate = crop.dar or Fraction(crop.width, crop.height)
    choices = [(label, Fraction(value.replace(":", "/")))
               for label, value in DISPLAY_ASPECT_PRESETS.items()
               if label not in ("2.21:1", "2.40:1")]
    label, nearest = min(choices, key=lambda item: abs(estimate / item[1] - 1))
    suggestion = label if abs(estimate / nearest - 1) <= Fraction(2, 100) else None
    basis = "assuming square pixels" if crop.sar is None else "using source SAR"
    suggestion_note = (f"Suggested display aspect: {suggestion} ({basis})." if suggestion else
                       f"No preset within 2% of estimated display aspect {float(estimate):.3f}:1 ({basis}).")
    if display_aspect == "suggested":
        display_aspect = DISPLAY_ASPECT_PRESETS[suggestion] if suggestion else None
    if display_aspect is not None:
        try:
            ratio = Fraction(display_aspect.replace(":", "/"))
        except (ValueError, ZeroDivisionError):
            raise ValueError("Display aspect must be a positive ratio such as 16:9 or 11:5.") from None
        if ratio <= 0:
            raise ValueError("Display aspect must be positive.")
        display_aspect = f"{ratio.numerator}:{ratio.denominator}"
    command = build_encode_command(source, output, video, hevc=hevc,
                                   display_aspect=display_aspect,
                                   audio=evidence.audio, cq=cq)
    aspect_note = (f"Display aspect set to {display_aspect} without resizing." if display_aspect else
                   "Preserve source pixel aspect ratio. No display aspect override is applied.")
    explanations = [video.note, audio_summary(evidence.audio), suggestion_note, aspect_note]
    if command:
        preset = f"{'H.265' if hevc else 'H.264'} NVENC CQ {command[command.index('-cq') + 1]}"
        explanations += [
            f"Output: {output}",
            f"Delivery uses {preset} in {output.suffix[1:].upper()}.",
            "The -n option protects any existing output.",
        ]
        if cuda_cleanup:
            explanations.append("CUDA bilateral cleanup runs after cadence treatment and crop.")
    video_label = {
        None: "Review cadence",
        "progressive": "Keep frames",
        "fieldmatch_tff": "Field match TFF",
        "fieldmatch_bff": "Field match BFF",
        "deinterlace": "Deinterlace 2x",
        "detelecine": "Detelecine 3:2",
    }[video.treatment]
    audio_label = {
        "none": "No audio", "copy": "Copy AAC", "aac": "Encode AAC",
        "mono": "Mono", "mono_left": "Mono (L)", "mono_right": "Mono (R)",
    }[evidence.audio.action]
    edges = crop.final
    decision_summary = (
        video_label, audio_label, f"{crop.width}x{crop.height}",
        f"{edges.left}/{edges.right}/{edges.top}/{edges.bottom}", display_aspect or "",
    )
    return DeliveryPlan(format_crop_plan(evidence.crop, crop, include_filter=False),
                        output, command, tuple(explanations), suggestion_note, decision_summary)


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

    evidence = analyze_video(args.video, trace=args.trace, samples=args.samples,
                             cadence_windows=args.cadence_windows,
                             cadence_window_frames=args.cadence_window_frames, seed=args.seed,
                             sample_ends=args.sample_ends)
    if evidence.cadence_frames is not None:
        print(f"Cadence sampled {evidence.cadence_frames} frames in {evidence.cadence_windows} windows")
        if evidence.cadence_extra_windows:
            print(f"Added {evidence.cadence_extra_windows} windows to improve cadence coverage.")
    analysis, cadence = evidence.crop, evidence.cadence
    crop = plan_crop(analysis, dimension_multiple=args.mod, sar=evidence.sar, snap_size=args.snap_size)
    result = build_video_parameters(crop, cadence, treatment=args.treatment,
                                    cuda_cleanup=args.cuda_cleanup)
    print(cadence)
    print("Evidence windows:", cadence.window_counts)
    if detail := cadence.inconclusive_detail():
        print(f"Inconclusive breakdown: {detail}.")
    print(audio_summary(evidence.audio))
    print(format_crop_plan(analysis, crop, include_filter=False))
    print(result.note)
    if not result.args:
        return 2
    print(f'FFmpeg video parameters: -vf "{result.args[1]}"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
