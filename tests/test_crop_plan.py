from fractions import Fraction
from dataclasses import replace

import pytest

from crop_area_detection import CropAnalysis, EdgeAnalysis
from crop_plan import CropInsets, format_crop_plan, plan_crop


def analysis():
    crops = {"left": 3, "right": 13, "top": 0, "bottom": 12}
    return CropAnalysis(720, 576, {
        edge: EdgeAnalysis(depth, depth, (), None, depth, 0, "detected", None)
        for edge, depth in crops.items()
    })


def test_direct_420_plan_preserves_subtitle_safe_bounds():
    result = analysis()
    plan = plan_crop(result, sar=Fraction(16, 15))
    assert plan.raw == CropInsets(3, 13, 0, 12)
    assert plan.final == CropInsets(2, 12, 0, 12)
    assert plan.ffmpeg_filter == "crop=706:564:2:0:exact=1"
    assert plan.dar == Fraction(706, 564) * Fraction(16, 15)
    report = format_crop_plan(result, plan)
    assert report.count("Crop suggestion:") == report.count("Aligned crop:") == 1
    assert report.endswith("Aligned crop:    left=2 right=12 top=0 bottom=12\n"
                           "Final image size: 706x564 (mod 2)")
    assert report.index("Detected edge evidence") < report.index("Crop suggestion:")
    assert "nearest 4:3" in report


def test_full_chroma_origin_keeps_odd_crop_with_even_dimensions():
    plan = plan_crop(analysis(), origin_alignment=(1, 1))
    assert plan.final == plan.raw
    assert plan.ffmpeg_filter == "crop=704:564:3:0:exact=1"


def test_preferred_multiple_falls_back_within_restore_budget():
    result = analysis()
    plan = plan_crop(result, dimension_multiple=16)
    assert plan.dimension_multiple == 2
    assert "mod 16 unavailable within 3 px retained per edge; using mod 2" in format_crop_plan(result, plan)
    assert "Preferred alignment: mod 2 applied." in format_crop_plan(result, plan_crop(result))
    with pytest.raises(ValueError, match="No aligned crop"):
        plan_crop(analysis(), max_restore=0)


def test_report_explains_tilt_left_by_subtitle_cap_and_alignment():
    result = analysis()
    result.edges["bottom"] = replace(result.edges["bottom"], tilt_extent=7,
                                     recommended_crop=1, subtitle_limit=1)
    plan = plan_crop(result)
    report = format_crop_plan(result, plan)
    assert "Recurring VHS tilt: 7 px" in report
    assert "Bottom: 7 px of tilt remains after the aligned crop." in report
    assert "Possible subtitle foreground caps the suggested bottom crop at 1 px." in report
