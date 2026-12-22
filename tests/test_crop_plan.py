from fractions import Fraction
from dataclasses import replace

import pytest

from vidutils.crop.crop_area_detection import CropAnalysis, EdgeAnalysis
from vidutils.crop.crop_plan import CropInsets, format_crop_plan, plan_crop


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


def test_detected_tilt_sets_minimum_even_with_an_older_subtitle_capped_crop():
    result = analysis()
    result.edges["bottom"] = replace(result.edges["bottom"], tilt_extent=7,
                                     recommended_crop=1, subtitle_limit=1)
    plan = plan_crop(result)
    report = format_crop_plan(result, plan)
    assert "Recurring VHS tilt: 7 px" in report
    assert plan.final.bottom == 8
    assert "bottom +7 px cropped" in report


@pytest.mark.parametrize(("multiple", "bottom", "height"), [(2, 12, 564), (8, 16, 560)])
def test_alignment_can_crop_deeper_to_keep_tilt_out(multiple, bottom, height):
    result = analysis()
    result.edges["left"] = replace(result.edges["left"], recommended_crop=7)
    result.edges["right"] = replace(result.edges["right"], recommended_crop=14)
    result.edges["bottom"] = replace(result.edges["bottom"], recommended_crop=11, tilt_extent=11)
    plan = plan_crop(result, dimension_multiple=multiple, snap_size=True)
    assert plan.dimension_multiple == multiple
    assert (plan.final.bottom, plan.height) == (bottom, height)


def test_report_identifies_middle_only_sampling():
    result = replace(analysis(), sampled=True, sample_end_trim=.125)
    assert "middle 75% of the clip (first and last 12.5% skipped)" in format_crop_plan(result, plan_crop(result))


def test_square_pixel_snap_retains_four_rows_per_edge():
    result = replace(analysis(), width=1280, height=720)
    for name, depth in zip(("left", "right", "top", "bottom"), (0, 0, 86, 70)):
        result.edges[name] = replace(result.edges[name], recommended_crop=depth,
                                     active_picture_inset=depth, defect_types=("black_bar",))
    plan = plan_crop(result, dimension_multiple=8, snap_size=True)
    assert plan.snapped_from == (1280, 568)
    assert plan.final == CropInsets(0, 0, 80, 64)
    assert (plan.width, plan.height) == (1280, 576)
    assert "If pixels are square: 20:9" in format_crop_plan(result, plan)
    assert not plan_crop(result, dimension_multiple=8, snap_size=True,
                         sar=Fraction(16, 15)).square_pixel_preset
    result.edges["bottom"] = replace(result.edges["bottom"], tilt_extent=68)
    assert not plan_crop(result, dimension_multiple=8, snap_size=True).square_pixel_preset
    result.edges["bottom"] = replace(result.edges["bottom"], tilt_extent=None,
                                     defect_types=("black_bar", "noise"))
    assert not plan_crop(result, dimension_multiple=8, snap_size=True).square_pixel_preset
