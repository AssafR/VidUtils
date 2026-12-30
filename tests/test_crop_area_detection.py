from pathlib import Path

import cv2
import numpy as np
import pytest

from vidutils.crop.crop_area_detection import (
    _edge_visibility,
    _weighted_depth,
    analyze_crop_frame,
    analyze_crop_frames,
    analyze_crop_video,
    CropDetector,
    draw_crop_overlay,
    resolve_crop,
)
from vidutils.crop.crop_edge_measurement import EdgeObservation, measure_frame_edges
from vidutils.crop.crop_video import SampledFrame


DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.parametrize(("speck_x", "persists", "cap", "checks"), [
    (5, False, 20, 1),
    (5, True, 17, 1),
    (155, False, 17, 0),
])
def test_only_isolated_crop_limiting_specks_need_temporal_confirmation(speck_x, persists, cap, checks):
    frame = np.full((192, 320), 100, dtype=np.uint8)
    frame[-32:] = 0
    frame[-32:-25, 145:151] = 240
    frame[-23, speck_x:speck_x + 2] = 240
    detector = CropDetector()
    detector.observe(SampledFrame(100, frame))
    calls = []

    def check(index, box):
        calls.append((index, box))
        return persists

    result = resolve_crop(detector.finish(), check_tiny_mark=check)
    assert result.edges["bottom"].subtitle_limit == cap
    assert len(calls) == checks
    assert result.ignored_transient_marks == int(checks == 1 and not persists)


def test_shallow_matte_requires_support_for_one_row_of_bleed():
    frame = np.full((192, 320), 110, dtype=np.uint8)
    frame[-6:] = 0
    patch = frame.copy()
    patch[-20:-6] = 20
    patch[-17:-5, 150:158] = 240
    line = patch.copy()
    line[-17:-5, 169:177] = 240
    isolated = analyze_crop_frames([frame] * 8 + [patch]).edges["bottom"]
    assert isolated.recommended_crop == isolated.active_picture_inset == 6
    assert isolated.subtitle_cap_before_logos is None
    supported = analyze_crop_frames([frame] * 8 + [line]).edges["bottom"]
    assert supported.active_picture_inset == 6
    assert supported.subtitle_limit == 0


def test_visible_picture_gets_more_weight_in_boundary_consensus():
    dark = np.full((32, 32), 24, dtype=np.uint8)
    bright = np.full_like(dark, 160)
    weights = [_edge_visibility(dark, 4)] + [_edge_visibility(bright, 8)] * 4
    assert 1 <= weights[0] < weights[1] <= 1.25
    assert _weighted_depth([4, 8, 8, 8, 8], weights, .20) == 8


def picture():
    rng = np.random.default_rng(43)
    row = rng.integers(85, 200, size=320, dtype=np.uint8)
    return np.tile(row, (192, 1))


def test_asymmetric_bars():
    frame = picture()
    frame[:, :7] = 0
    frame[:, -13:] = 0
    frame[-32:] = 0
    observations = measure_frame_edges(frame)
    assert isinstance(observations["left"], EdgeObservation)
    assert tuple(observations[key].inset for key in ("left", "right", "top", "bottom")) == (7, 13, 0, 32)
    assert observations["bottom"].field_depths == (32, 31)
    result = analyze_crop_frame(frame)
    assert result.rectangle == (7, 0, 307, 160)


def test_subtitle_on_unsampled_frame_sets_global_limit():
    empty = picture()
    empty[-32:] = 0
    text = empty.copy()
    text[163:175, 150:154] = 220
    text[175:177, 160:162] = 180  # Detached punctuation.
    result = analyze_crop_frames([empty, text, empty], sample_every=2)
    assert result.edges["bottom"].active_picture_inset == 32
    assert 0 < result.edges["bottom"].recommended_crop <= 192 - 177 - 3


@pytest.mark.parametrize(("matching", "expected_cap", "excluded"), [(10, 19, 1), (9, 19, 1), (8, 0, 0)])
def test_dominant_layout_rejects_menu_cap_but_keeps_rare_low_glyph(matching, expected_cap, excluded):
    movie = np.full((192, 320), 110, dtype=np.uint8)
    movie[:32] = movie[-32:] = 0
    subtitled = movie.copy()
    subtitled[-35:-24, 153:160] = 210
    menu = np.full_like(movie, 100)
    menu[-8:] = 0
    menu[-7:-2, 150:157] = 210
    dark = np.zeros_like(movie)
    result = analyze_crop_frames([movie] * (matching - 1) + [subtitled, menu, dark])
    assert result.letterbox.matching == matching
    assert result.letterbox.outlying == 1
    assert result.letterbox.excluded == excluded
    assert result.edges["bottom"].subtitle_limit == expected_cap


def test_uncertain_layout_keeps_its_subtitle_candidate():
    movie = np.full((192, 320), 110, dtype=np.uint8)
    movie[:32] = movie[-32:] = 0
    dark = movie.copy()
    dark[32:-32] = 32  # Picture is visible to the matte scan but not a clear layout vote.
    dark[-35:-19, 153:160] = 210
    result = analyze_crop_frames([movie] * 10 + [dark])
    assert result.letterbox.matching == 10
    assert result.letterbox.outlying == 0
    assert result.edges["bottom"].subtitle_limit == 14


def test_recurring_gray_side_bars_and_dark_scene_with_no_fixed_boundary():
    rng = np.random.default_rng(17)
    frames = [rng.integers(42, 145, size=(192, 320), dtype=np.uint8) for _ in range(10)]
    gray_bars = [frame.copy() for frame in frames]
    for frame in gray_bars:
        frame[:, :24] = 23
        frame[:, -32:] = 25
        frame[:, -4:] = 8
    result = analyze_crop_frames(gray_bars)
    assert result.edges["left"].recommended_crop >= 22
    assert result.edges["right"].recommended_crop >= 30

    for index, frame in enumerate(gray_bars):
        frame[:, -41 if index < 5 else -32:] = 25
    result = analyze_crop_frames(gray_bars)
    assert 30 <= result.edges["right"].recommended_crop <= 32

    for depth, frame in enumerate(frames):
        frame[:, :4 + depth * 5] = 23
    assert analyze_crop_frames(frames).edges["left"].recommended_crop == 0


def test_black_bar_depths_distinguish_a_bright_subtitle_from_full_frame_picture():
    from vidutils.crop.crop_layout import letterbox_outliers

    layouts = [(85, 59)] * 10 + [(163, None)]
    mattes = [(86, 89)] * 10 + [(2, 180)]
    excluded, evidence = letterbox_outliers(layouts, 85, 89, matte_depths=mattes)
    assert excluded == {10}
    assert (evidence.matching, evidence.outlying) == (10, 1)


@pytest.mark.parametrize("side", ["left", "right"])
def test_side_subtitle_requires_a_coherent_line(side):
    frame = picture() // 2
    frame[:, :12] = 0
    isolated = frame.copy()
    isolated[139:154, 7:13] = 240
    subtitle = isolated.copy()
    subtitle[139:154, 16:22] = 240
    subtitle[139:154, 26:32] = 240
    if side == "right":
        isolated, subtitle = isolated[:, ::-1], subtitle[:, ::-1]
    assert analyze_crop_frame(isolated).edges[side].recommended_crop == 12
    edge = analyze_crop_frame(subtitle).edges[side]
    assert edge.active_picture_inset == 12
    assert edge.subtitle_limit == edge.recommended_crop == 2


def test_dark_content_and_uninformative_frame():
    assert analyze_crop_frame(picture() // 3).rectangle == (0, 0, 320, 192)
    black = np.zeros((192, 320), dtype=np.uint8)
    assert measure_frame_edges(black) == {}
    result = analyze_crop_frame(black)
    assert all(edge.status == "insufficient" for edge in result.edges.values())


def test_noise_only():
    frame = np.full((192, 320), 110, dtype=np.uint8)
    frame[-7:] = np.random.default_rng(42).integers(50, 220, (7, 320), dtype=np.uint8)
    bottom = analyze_crop_frame(frame).edges["bottom"]
    assert bottom.active_picture_inset == 7
    assert "noise" in bottom.defect_types


def test_bottom_tilt_with_black_strip_and_uneven_fields():
    clean = picture()
    damaged = clean.copy()
    damaged[-3:] = 0
    for depth in range(3, 11):
        if depth < 8 or depth % 2 == 0:
            damaged[-1 - depth] = np.roll(clean[-1 - depth], (depth - 2) * 2)
    result = analyze_crop_frames([damaged] * 5)
    bottom = result.edges["bottom"]
    assert bottom.active_picture_inset == 11
    assert bottom.field_depths == (8, 11)
    assert set(bottom.defect_types) == {"black_bar", "tilt"}
    assert result.edges["top"].recommended_crop == 0
    assert analyze_crop_frames([clean] * 5 + [damaged]).edges["bottom"].recommended_crop == 0
    recurring = analyze_crop_frames([clean] * 4 + [damaged] * 6).edges["bottom"]
    assert recurring.active_picture_inset == 0
    assert recurring.tilt_extent == recurring.recommended_crop == 11
    assert recurring.residual_distortion == 0
    dark_edge = clean.copy()
    dark_edge[-48:] = 0
    mixed = analyze_crop_frames([dark_edge] * 6 + [damaged] * 4)
    assert mixed.edges["bottom"].tilt_extent == 11


def detached_band(depth=13, shift=80):
    # Soft VHS detail keeps the first rows above the black strip quiet.
    rng = np.random.default_rng(42)
    row = rng.integers(70, 180, (1, 720), dtype=np.uint8)
    frame = np.tile(cv2.GaussianBlur(row, (9, 1), 2), (192, 1))
    frame[-5:] = 0
    frame[-depth:-5] = np.roll(frame[-depth:-5], shift, axis=1)
    return frame


def test_detached_tilt_recurs_beyond_the_black_border():
    clean = detached_band(shift=0)
    frames = [detached_band(depth, shift) for depth, shift in [(12, 80), (13, -90), (14, 105)]]
    bottom = analyze_crop_frames([clean, clean, *frames]).edges["bottom"]
    assert bottom.active_picture_inset == 5
    assert bottom.tilt_extent == bottom.recommended_crop == 13


def test_detached_tilt_requires_a_recurring_boundary_across_the_picture():
    clean = detached_band(shift=0)
    partial = detached_band()
    partial[:, 360:] = clean[:, 360:]
    for frames in ([clean] * 5, [partial] * 5, [clean] * 3 + [detached_band()] * 3,
                   [detached_band(depth) for depth in (11, 17, 23, 29, 13)]):
        bottom = analyze_crop_frames(frames).edges["bottom"]
        assert bottom.tilt_extent is None
        assert bottom.recommended_crop == 5


def test_confirmed_tilt_takes_priority_over_subtitle_candidates():
    clean = picture() // 2
    damaged = clean.copy()
    damaged[-3:] = 0
    for depth in range(3, 11):
        damaged[-1 - depth] = np.roll(clean[-1 - depth], (depth - 2) * 2)
    text = damaged.copy()
    text[-22:-7, 155:160] = 240
    text[-7:-5, 164:166] = 240  # Detached punctuation below its glyph.
    bottom = analyze_crop_frames([damaged] * 5 + [text]).edges["bottom"]
    assert bottom.tilt_extent == bottom.recommended_crop == 11
    assert bottom.subtitle_limit is None


def test_confirmed_tilt_outweighs_weak_foreground_touching_picture():
    clean = picture() // 2
    damaged = clean.copy()
    damaged[-3:] = 0
    for depth in range(3, 11):
        damaged[-1 - depth] = np.roll(clean[-1 - depth], (depth - 2) * 2)
    streak = damaged.copy()
    streak[-16:-4, 150:158] = 240
    bottom = analyze_crop_frames([damaged] * 5 + [streak]).edges["bottom"]
    assert bottom.tilt_extent == bottom.recommended_crop == 11
    assert bottom.subtitle_limit is None


@pytest.mark.parametrize(("number", "left_range", "right_range", "last_text_row"),
                         [(1, range(11, 13), range(23, 24), 524),
                          (2, range(12, 13), range(23, 24), 518)])
def test_widescreen_images(number, left_range, right_range, last_text_row, tmp_path):
    frame = cv2.imread(str(DATA / f"widescreen_with_subtitles_{number}.png"))
    assert frame is not None
    result = analyze_crop_frame(frame)
    assert result.edges["left"].recommended_crop in left_range
    assert result.edges["right"].recommended_crop in right_range
    bottom = result.edges["bottom"]
    assert 20 < bottom.recommended_crop < bottom.active_picture_inset
    assert result.rectangle[3] > last_text_row + 3
    assert cv2.imwrite(str(tmp_path / "overlay.png"), draw_crop_overlay(frame, result))


def test_torchwood_video():
    result = analyze_crop_video(DATA / "Torchwood heb_subtitles_widescreen_1.mkv")
    left, right, bottom = (result.edges[key] for key in ("left", "right", "bottom"))
    assert left.recommended_crop in range(14, 16)
    assert right.recommended_crop in range(16, 23)
    assert 20 < bottom.recommended_crop < bottom.active_picture_inset


def test_jeremiah_bottom_tilt():
    # Keep the calibration tied to the original whole-clip sample.
    result = analyze_crop_video(DATA / "Jeremiah - VHS tilt band example 1.mkv", end_trim=0)
    bottom = result.edges["bottom"]
    assert set(bottom.defect_types) >= {"black_bar", "tilt"}
    assert bottom.recommended_crop in range(8, 10)
    assert bottom.tilt_extent in range(8, 10)
    assert result.edges["left"].recommended_crop == 4
    assert result.edges["right"].recommended_crop == 16
    assert result.edges["top"].recommended_crop == 0


def test_buffy_recurring_bottom_tilt():
    result = analyze_crop_video(DATA / "Buffy  VHS tilt band example 2.mkv")
    bottom = result.edges["bottom"]
    assert bottom.tilt_extent in range(11, 14)
    assert bottom.recommended_crop in range(11, 14)
    assert bottom.residual_distortion == 0


def test_video_sampling_is_repeatable_and_configurable():
    path = DATA / "Jeremiah - VHS tilt band example 1.mkv"
    first = analyze_crop_video(path, sample_count=12, seed=7)
    assert first.sampled
    assert first.sample_end_trim == .125
    assert first.frames_analyzed == 12
    assert first == analyze_crop_video(path, sample_count=12, seed=7)
    full = analyze_crop_video(path, sample_count=None)
    assert not full.sampled
    assert full.frames_analyzed > first.frames_analyzed
