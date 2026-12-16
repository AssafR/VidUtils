"""Plan a subtitle-safe crop for an FFmpeg re-encode."""

import argparse
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import product
from pathlib import Path

import cv2

from crop_area_detection import CropAnalysis
from crop_layout import DEFAULT_LAYOUT_AGREEMENT_PERCENT
from crop_video import DEFAULT_CROP_END_TRIM, analyze_crop_video

SQUARE_PIXEL_PRESETS = (
    (640, 480), (768, 576), (1024, 576),
    (1280, 536), (1280, 544), (1280, 576), (1280, 640), (1280, 692), (1280, 720),
    (1920, 1080), (3840, 2160),
    (1998, 1080), (2048, 858), (3996, 2160), (4096, 1716),
)
EDGE_NAMES = ("left", "right", "top", "bottom")


@dataclass(frozen=True)
class CropInsets:
    left: int
    right: int
    top: int
    bottom: int


@dataclass(frozen=True)
class CropPlan:
    raw: CropInsets
    final: CropInsets
    width: int
    height: int
    dimension_multiple: int
    sar: Fraction | None
    preferred_multiple: int | None = None
    max_restore: int = 3
    square_pixel_preset: bool = False
    snapped_from: tuple[int, int] | None = None
    snap_size_requested: bool = False

    @property
    def dar(self) -> Fraction | None:
        return Fraction(self.width, self.height) * self.sar if self.sar else None

    @property
    def ffmpeg_filter(self) -> str:
        return f"crop={self.width}:{self.height}:{self.final.left}:{self.final.top}:exact=1"


def _align_axis(size, near, far, multiple, origin_step, max_restore, near_tilt, far_tilt):
    def allowed(depth, tilt, extra):
        minimum = max(tilt, depth - max_restore)
        maximum = max(depth, tilt) + (extra if tilt else 0)
        return range(minimum, min(maximum, size - 1) + 1)

    candidates = [
        (removed_near, removed_far)
        for removed_near in allowed(near, near_tilt, multiple + origin_step - 2)
        for removed_far in allowed(far, far_tilt, multiple - 1)
        if removed_near % origin_step == 0
        and size - removed_near - removed_far > 0
        and (size - removed_near - removed_far) % multiple == 0
    ]
    # Minimize changes, then prefer keeping pixels and minimizing center shift.
    return min(candidates, key=lambda p: (
        abs(near - p[0]) + abs(far - p[1]), sum(p),
        abs((near - p[0]) - (far - p[1])), -p[0]
    ), default=None)


def plan_crop(analysis: CropAnalysis, *, dimension_multiple: int = 2,
              origin_alignment: tuple[int, int] = (2, 2),
              max_restore: int = 3, sar: Fraction | None = None,
              snap_size: bool = False) -> CropPlan:
    """Align the crop while keeping every detected VHS tilt row outside it.

    Clean edges may restore up to max_restore pixels. Tilt edges may crop
    extra pixels to reach the requested alignment.
    Multiples of 8 and 16 are preferences and fall back to mod 2. Set
    origin_alignment=(1, 1) for a full-chroma crop before 4:2:0 conversion.
    """
    if dimension_multiple not in (2, 8, 16) or max_restore < 0:
        raise ValueError("Expected mod 2, 8 or 16 and a nonnegative restore limit")
    if any(step < 1 for step in origin_alignment) or (sar is not None and sar <= 0):
        raise ValueError("Origin alignment and SAR must be positive")
    raw = CropInsets(*(analysis.edges[name].recommended_crop
                       for name in EDGE_NAMES))
    tilt = CropInsets(*(analysis.edges[name].tilt_extent or 0 for name in EDGE_NAMES))
    for multiple in dict.fromkeys((dimension_multiple, 2)):
        horizontal = _align_axis(analysis.width, raw.left, raw.right, multiple,
                                 origin_alignment[0], max_restore, tilt.left, tilt.right)
        vertical = _align_axis(analysis.height, raw.top, raw.bottom, multiple,
                               origin_alignment[1], max_restore, tilt.top, tilt.bottom)
        if horizontal and vertical:
            final = CropInsets(*horizontal, *vertical)
            plan = CropPlan(raw, final, analysis.width - sum(horizontal),
                            analysis.height - sum(vertical), multiple, sar,
                            preferred_multiple=dimension_multiple, max_restore=max_restore,
                            snap_size_requested=snap_size)
            return _snap_to_preset(analysis, plan, origin_alignment) if snap_size else plan
    raise ValueError("No aligned crop within the restore limit. Consider padding or a larger restore limit.")


def _snap_to_preset(analysis, plan, origin_alignment):
    """Try nearby rasters without restoring noise or exceeding the raw crop."""
    if plan.sar not in (None, 1):
        return plan
    aligned = tuple(getattr(plan.final, name) for name in EDGE_NAMES)
    ranges = []
    for name, base in zip(EDGE_NAMES, aligned):
        edge = analysis.edges[name]
        noise_depth = (edge.active_picture_inset or 0) if "noise" in edge.defect_types else 0
        if "black_bar" in edge.defect_types:
            minimum = max(0, base - 4, edge.tilt_extent or 0, min(base, noise_depth))
        else:
            minimum = base
        ranges.append(range(minimum, min(base + 4, max(base, getattr(plan.raw, name))) + 1))
    candidates = []
    for insets in product(*ranges):
        left, right, top, bottom = insets
        if left % origin_alignment[0] or top % origin_alignment[1]:
            continue
        size = analysis.width - left - right, analysis.height - top - bottom
        if size not in SQUARE_PIXEL_PRESETS or any(n % plan.dimension_multiple for n in size):
            continue
        dl, dr, dt, db = (value - base for value, base in zip(insets, aligned))
        score = (abs(dl) + abs(dr) + abs(dt) + abs(db), abs(dl - dr) + abs(dt - db))
        candidates.append((score, size, insets))
    if not candidates:
        return plan
    _, (width, height), insets = min(candidates)
    prior = (plan.width, plan.height)
    return replace(plan, final=CropInsets(*insets), width=width, height=height,
                   square_pixel_preset=True, snapped_from=prior if prior != (width, height) else None)


def _source_sar(path: Path) -> Fraction | None:
    capture = cv2.VideoCapture(str(path))
    try:
        num = int(capture.get(cv2.CAP_PROP_SAR_NUM))
        den = int(capture.get(cv2.CAP_PROP_SAR_DEN))
        return Fraction(num, den) if num > 0 and den > 0 else None
    finally:
        capture.release()


def format_crop_plan(analysis: CropAnalysis, plan: CropPlan, *, include_filter: bool = True) -> str:
    def insets(value):
        return f"left={value.left} right={value.right} top={value.top} bottom={value.bottom}"

    raw_size = (analysis.width - plan.raw.left - plan.raw.right,
                analysis.height - plan.raw.top - plan.raw.bottom)
    lines = [
        f"Source: {analysis.width}x{analysis.height}, {analysis.frames_analyzed} frames analyzed"
        + (" (sampled)" if analysis.sampled else ""),
        "",
        "Detected edge evidence (source pixels)",
    ]
    if analysis.sample_end_trim:
        trim = analysis.sample_end_trim
        lines.insert(1, f"Crop sample: middle {(1 - 2 * trim) * 100:g}% of the clip "
                        f"(first and last {trim * 100:g}% skipped).")
    if analysis.letterbox is not None:
        layout = analysis.letterbox
        confident = layout.matching + layout.outlying
        lines.append(f"Letterbox layout: {layout.matching} of {confident} confidently classified "
                     f"frames matched (threshold {DEFAULT_LAYOUT_AGREEMENT_PERCENT}%); "
                     f"{layout.excluded} excluded from subtitle caps.")
        if layout.excluded:
            lines.append("The crop targets the dominant layout and may trim other segments.")
    if analysis.ignored_logo_marks:
        lines.append("Persistent corner logo matches were excluded from subtitle protection.")
    if analysis.ignored_transient_marks:
        lines.append(f"Subtitle check: ignored {analysis.ignored_transient_marks} isolated tiny "
                     "marks absent from neighboring frames.")
    for name, edge in analysis.edges.items():
        kinds = ", ".join(edge.defect_types) or edge.status
        lines.append(f"{name.title()}: {kinds}; picture inset {edge.active_picture_inset}; "
                     f"observed range {edge.observed_range}; subtitle cap {edge.subtitle_limit}")
        if edge.subtitle_cap_before_logos is not None:
            after = (f"{edge.subtitle_cap_after_logos} px"
                     if edge.subtitle_cap_after_logos is not None else "none")
            lines.append(f"  Logo exclusion changed the subtitle cap from "
                         f"{edge.subtitle_cap_before_logos} px to {after}.")
        if edge.subtitle_frame is not None:
            location = f", box x/y/width/height {edge.subtitle_box}" if edge.subtitle_box else ""
            lines.append(f"  Remaining cap set by possible text at source frame "
                         f"{edge.subtitle_frame}{location}.")
        if edge.tilt_extent is not None:
            lines.append(f"  Recurring VHS tilt: {edge.tilt_extent} px; "
                         f"even/odd field depths: {edge.field_depths}")
    lines.extend((
        "",
        f"Crop suggestion: {insets(plan.raw)} -> {raw_size[0]}x{raw_size[1]}",
    ))
    if include_filter:
        lines.append(f'FFmpeg filter: -vf "{plan.ffmpeg_filter}"')
    adjustments = []
    for name in EDGE_NAMES:
        change = getattr(plan.raw, name) - getattr(plan.final, name)
        if change > 0:
            adjustments.append(f"{name} +{change} px kept")
        elif change < 0:
            adjustments.append(f"{name} +{-change} px cropped")
    if adjustments:
        lines.append("Alignment adjustment: " + ", ".join(adjustments))
    if plan.snapped_from:
        previous_width, previous_height = plan.snapped_from
        lines.append(f"Size snap: {previous_width}x{previous_height} -> {plan.width}x{plan.height} "
                     "(square-pixel preset; crop only).")
    elif plan.square_pixel_preset:
        lines.append("Size snap: aligned size already matches a square-pixel preset.")
    elif plan.snap_size_requested:
        lines.append("Size snap: no compatible preset within the safe adjustment limits.")
    if plan.dar is None:
        lines.append("Display aspect ratio: unknown (source SAR unavailable)")
        if plan.square_pixel_preset:
            ratio = Fraction(plan.width, plan.height)
            lines.append(f"If pixels are square: {ratio.numerator}:{ratio.denominator} display aspect.")
    else:
        standard = min((Fraction(4, 3), Fraction(16, 9), Fraction(3, 2), Fraction(1)),
                       key=lambda value: abs(plan.dar / value - 1))
        error = abs(plan.dar / standard - 1) * 100
        lines.append(f"SAR {plan.sar.numerator}:{plan.sar.denominator}, DAR {float(plan.dar):.4f}:1"
                     f" (nearest {standard.numerator}:{standard.denominator}, {float(error):.2f}% off)")
    preferred = plan.preferred_multiple or plan.dimension_multiple
    if preferred != plan.dimension_multiple:
        lines.append(f"Preferred alignment: mod {preferred} unavailable within "
                     f"{plan.max_restore} px retained per edge; using mod {plan.dimension_multiple}.")
    else:
        lines.append(f"Preferred alignment: mod {preferred} applied.")
    lines.extend((
        "",
        f"Aligned crop:    {insets(plan.final)}",
        f"Final image size: {plan.width}x{plan.height} (mod {plan.dimension_multiple})",
    ))
    return "\n".join(lines)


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
        plan = plan_crop(analysis, dimension_multiple=args.mod,
                         origin_alignment=(args.x_step, args.y_step),
                         max_restore=args.max_restore,
                         sar=args.sar if args.sar is not None else _source_sar(args.video),
                         snap_size=args.snap_size)
    except ValueError as exc:
        parser.error(str(exc))
    print(format_crop_plan(analysis, plan))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
