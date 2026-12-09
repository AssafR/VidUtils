"""Plan a subtitle-safe crop for an FFmpeg re-encode."""

import argparse
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cv2

from crop_area_detection import CropAnalysis
from crop_video import analyze_crop_video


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

    @property
    def dar(self) -> Fraction | None:
        return Fraction(self.width, self.height) * self.sar if self.sar else None

    @property
    def ffmpeg_filter(self) -> str:
        return f"crop={self.width}:{self.height}:{self.final.left}:{self.final.top}:exact=1"


def _align_axis(size, near, far, multiple, origin_step, max_restore):
    candidates = [
        (removed_near, removed_far)
        for removed_near in range(max(0, near - max_restore), near + 1)
        for removed_far in range(max(0, far - max_restore), far + 1)
        if removed_near % origin_step == 0
        and size - removed_near - removed_far > 0
        and (size - removed_near - removed_far) % multiple == 0
    ]
    # Minimize restored pixels, then minimize the center shift.
    return min(candidates, key=lambda p: (
        near + far - sum(p), abs((near - p[0]) - (far - p[1])), -p[0]
    ), default=None)


def plan_crop(analysis: CropAnalysis, *, dimension_multiple: int = 2,
              origin_alignment: tuple[int, int] = (2, 2),
              max_restore: int = 3, sar: Fraction | None = None) -> CropPlan:
    """Align the crop by restoring pixels only, up to max_restore per edge.

    Multiples of 8 and 16 are preferences and fall back to mod 2. Set
    origin_alignment=(1, 1) for a full-chroma crop before 4:2:0 conversion.
    """
    if dimension_multiple not in (2, 8, 16) or max_restore < 0:
        raise ValueError("Expected mod 2, 8 or 16 and a nonnegative restore limit")
    if any(step < 1 for step in origin_alignment) or (sar is not None and sar <= 0):
        raise ValueError("Origin alignment and SAR must be positive")
    raw = CropInsets(*(analysis.edges[name].recommended_crop
                       for name in ("left", "right", "top", "bottom")))
    for multiple in dict.fromkeys((dimension_multiple, 2)):
        horizontal = _align_axis(analysis.width, raw.left, raw.right, multiple,
                                 origin_alignment[0], max_restore)
        vertical = _align_axis(analysis.height, raw.top, raw.bottom, multiple,
                               origin_alignment[1], max_restore)
        if horizontal and vertical:
            final = CropInsets(*horizontal, *vertical)
            return CropPlan(raw, final, analysis.width - sum(horizontal),
                            analysis.height - sum(vertical), multiple, sar,
                            preferred_multiple=dimension_multiple, max_restore=max_restore)
    raise ValueError("No aligned crop within the restore limit. Consider padding or a larger restore limit.")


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
    for name, edge in analysis.edges.items():
        kinds = ", ".join(edge.defect_types) or edge.status
        lines.append(f"{name.title()}: {kinds}; picture inset {edge.active_picture_inset}; "
                     f"observed range {edge.observed_range}; subtitle cap {edge.subtitle_limit}")
        if edge.tilt_extent is not None:
            lines.append(f"  Recurring VHS tilt: {edge.tilt_extent} px; "
                         f"even/odd field depths: {edge.field_depths}")
    lines.extend((
        "",
        f"Crop suggestion: {insets(plan.raw)} -> {raw_size[0]}x{raw_size[1]}",
    ))
    if include_filter:
        lines.append(f'FFmpeg filter: -vf "{plan.ffmpeg_filter}"')
    adjustments = [f"{name} +{getattr(plan.raw, name) - getattr(plan.final, name)} px kept"
                   for name in ("left", "right", "top", "bottom")
                   if getattr(plan.raw, name) != getattr(plan.final, name)]
    if adjustments:
        lines.append("Alignment adjustment: " + ", ".join(adjustments))
    for name, edge in analysis.edges.items():
        if edge.tilt_extent is None:
            continue
        raw_depth = getattr(plan.raw, name)
        final_depth = getattr(plan.final, name)
        remaining = edge.tilt_extent - final_depth
        if remaining > 0:
            lines.append(f"{name.title()}: {remaining} px of tilt remains after the aligned crop.")
        if edge.subtitle_limit is not None and raw_depth < edge.tilt_extent:
            lines.append(f"  Possible subtitle foreground caps the suggested {name} crop "
                         f"at {edge.subtitle_limit} px.")
    if plan.dar is None:
        lines.append("Display aspect ratio: unknown (source SAR unavailable)")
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
    parser.add_argument("--sar", type=lambda value: Fraction(value.replace(":", "/")))
    args = parser.parse_args(argv)
    try:
        analysis = analyze_crop_video(args.video, seed=args.seed,
                                      sample_count=None if args.full_scan else args.samples)
        plan = plan_crop(analysis, dimension_multiple=args.mod,
                         origin_alignment=(args.x_step, args.y_step),
                         max_restore=args.max_restore,
                         sar=args.sar if args.sar is not None else _source_sar(args.video))
    except ValueError as exc:
        parser.error(str(exc))
    print(format_crop_plan(analysis, plan))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
