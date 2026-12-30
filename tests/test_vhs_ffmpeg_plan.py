import pytest
from pathlib import Path
from vidutils.crop.crop_area_detection import CropAnalysis, EdgeAnalysis

from vidutils.crop.crop_plan import CropInsets, CropPlan
from vidutils.vhs.interlacing_recommendation import InterlacingRecommendation, recommend_interlacing
from vidutils.vhs.pal_cadence_probe import measure_field_window, synthetic_frames
from vidutils.vhs.vhs_ffmpeg_plan import (
    _needs_more_cadence, analyze_video, build_encode_command, build_video_parameters, format_cmd_command,
    format_powershell_command, customer_output_path, mixed_delivery_treatment,
)
from vidutils.vhs.vhs_ffmpeg_plan import VideoAnalysis, plan_delivery
from vidutils.vhs.vhs_ffmpeg_plan import build_preview_command
from vidutils.audio.audio_channel_analysis import AudioAnalysis


def crop():
    insets = CropInsets(2, 12, 0, 12)
    return CropPlan(insets, insets, 706, 564, 2, None)


def test_disagreement_with_enough_votes_still_requests_more_windows():
    tied = InterlacingRecommendation("mixed", {"leave as-is": 4, "deinterlace candidate": 4})
    settled = InterlacingRecommendation("mixed", {"leave as-is": 3, "deinterlace candidate": 5})
    assert _needs_more_cadence(tied)
    assert not _needs_more_cadence(settled)


def recommendation(pattern, *, bottom_first=False):
    return recommend_interlacing(measure_field_window(
        synthetic_frames(pattern, bottom_first=bottom_first)))


def test_progressive_parameters_have_no_temporal_filter_or_forced_rate():
    result = build_video_parameters(crop(), recommendation([i // 2 for i in range(40)]))
    assert result.args == ("-vf", "setfield=prog,crop=706:564:2:0:exact=1")


def test_customer_command_keeps_source_safe_and_quotes_powershell_paths():
    result = build_video_parameters(crop(), recommendation([i // 2 for i in range(40)]))
    source = Path("Assaf's capture.mkv")
    output = Path("Assaf's capture_CUSTOMER.mp4")
    args = build_encode_command(source, output, result)
    assert "-n" in args and "-r" not in args and "-aspect" not in args
    assert "-fps_mode:v" not in args and "-enc_time_base:v" not in args
    assert "+faststart" in args and args[-1] == str(output)
    assert "'Assaf''s capture.mkv'" in format_powershell_command(args)
    with pytest.raises(ValueError, match="output must differ"):
        build_encode_command(source, source, result)


def test_cmd_command_uses_double_quotes_and_preserves_apostrophes():
    command = format_cmd_command(("ffmpeg", "-hide_banner", "-i", "Assaf's capture.mkv"))
    assert command == 'ffmpeg "-hide_banner" "-i" "Assaf\'s capture.mkv"'
    with pytest.raises(ValueError, match="PowerShell"):
        format_cmd_command(("ffmpeg", "100% capture.mkv"))


def test_preview_reuses_filters_but_skips_encoding_and_output(tmp_path):
    source, output = tmp_path / "Source clip.mkv", tmp_path / "customer.mkv"
    cadence = recommendation(list(range(40)))
    video = build_video_parameters(crop(), cadence, treatment="deinterlace", cuda_cleanup=True)
    encode = build_encode_command(source, output, video, hevc=True, display_aspect="16:9",
                                  audio=AudioAnalysis("aac", 1, "mono"))
    preview = build_preview_command(encode)
    assert preview[0] == "ffplay" and preview[-1] == str(source)
    assert preview[preview.index("-vf") + 1] == (
        encode[encode.index("-vf") + 1] + ",hwdownload,format=nv12,setdar=16/9")
    assert preview[preview.index("-af") + 1] == encode[encode.index("-af") + 1]
    assert not {"-c:v", "-c:a", "-cq", "-map", str(output)}.intersection(preview)
    assert not build_preview_command(())


def test_ambiguous_cadence_withholds_customer_command():
    result = build_video_parameters(crop(), recommendation([0] * 40))
    assert build_encode_command(Path("source.mkv"), Path("out.mp4"), result) == ()


@pytest.mark.parametrize(("progressive", "deinterlace", "inconclusive", "expected"), [
    (3, 5, 4, "deinterlace"),
    (2, 3, 0, "deinterlace"),
    (4, 1, 0, "progressive"),
    (2, 2, 0, None),
    (1, 2, 0, None),
    (3, 5, 17, None),
])
def test_mixed_delivery_thresholds(progressive, deinterlace, inconclusive, expected):
    cadence = InterlacingRecommendation("mixed", {
        "leave as-is": progressive, "deinterlace candidate": deinterlace,
        "inconclusive": inconclusive,
    })
    delivery = mixed_delivery_treatment(cadence)
    assert (delivery[0] if delivery else None) == expected
    parameters = build_video_parameters(crop(), cadence)
    assert bool(parameters.args) == (expected is not None)
    if expected:
        assert "Warning: mixed cadence" in parameters.note
    if expected == "deinterlace":
        assert parameters.doubles_frame_rate
        assert parameters.filters[0].startswith("bwdif=mode=send_field")


def test_field_matching_votes_prevent_delivery_tie_break():
    cadence = InterlacingRecommendation("mixed", {
        "leave as-is": 3, "deinterlace candidate": 5, "field match (top-first cross pairing)": 1,
    })
    assert mixed_delivery_treatment(cadence) is None
    assert not build_video_parameters(crop(), cadence).args


@pytest.mark.parametrize("mkv", [False, True])
@pytest.mark.parametrize("hevc", [False, True])
def test_customer_container_and_codec_can_be_selected_independently(mkv, hevc):
    source = Path("Capture.mkv")
    video = build_video_parameters(crop(), recommendation(list(range(40))),
                                   treatment="deinterlace")
    output = customer_output_path(source, video, 25, mkv=mkv)
    args = build_encode_command(source, output, video, hevc=hevc)
    assert output.name == "Capture_CUSTOMER_50p" + (".mkv" if mkv else ".mp4")
    assert args[args.index("-c:v") + 1] == ("hevc_nvenc" if hevc else "h264_nvenc")
    assert args[args.index("-cq") + 1] == ("25" if hevc else "23")
    assert args[args.index("-profile:v") + 1] == ("main" if hevc else "high")
    assert ("+faststart" in args) == (not mkv)


@pytest.mark.parametrize(("selected", "tag"), [
    (None, None), ("16:9", "16:9"), ("2.21", "221:100"), ("suggested", "11:5"),
])
def test_letterboxed_mkv_suggests_aspect_but_only_applies_selection(selected, tag):
    edges = {edge: EdgeAnalysis(depth, depth, ("black_bar",) if depth else (),
                               None, None, 0, "detected", None)
             for edge, depth in zip(("left", "right", "top", "bottom"), (0, 0, 86, 50))}
    evidence = VideoAnalysis(CropAnalysis(1280, 720, edges),
                             recommendation([i // 2 for i in range(40)]), 51, 1, None)
    plan = plan_delivery(Path("capture.mkv"), evidence, mkv=True, display_aspect=selected)
    assert "2.20:1 (11:5) (assuming square pixels)" in plan.aspect_suggestion
    assert "crop=1280:584:0:86:exact=1" in plan.command[plan.command.index("-vf") + 1]
    if tag:
        assert plan.command[plan.command.index("-aspect") + 1] == tag
        preview = build_preview_command(plan.command)
        assert preview[preview.index("-vf") + 1].endswith("setdar=" + tag.replace(":", "/"))
    else:
        assert "-aspect" not in plan.command


def test_ntsc_field_rate_matches_customer_filename_and_explanation():
    edges = {side: EdgeAnalysis(0, 0, (), None, None, 0, "clean", None)
             for side in ("left", "right", "top", "bottom")}
    evidence = VideoAnalysis(CropAnalysis(720, 480, edges),
                             recommendation(list(range(40))), 51, 1, None, source_fps=30000 / 1001)
    plan = plan_delivery(Path("Tape.mkv"), evidence, treatment="deinterlace", mkv=True)
    assert plan.output.name == "Tape_CUSTOMER_59.94p.mkv"
    assert "59.94p" in plan.explanations[0]
    assert plan.command[plan.command.index("-fps_mode:v") + 1] == "passthrough"
    assert plan.command[plan.command.index("-enc_time_base:v") + 1] == "filter"
    assert "-r" not in plan.command


def test_inconclusive_cadence_expands_sample_once(monkeypatch):
    calls = []
    still = list(synthetic_frames([0] * 40))
    moving = list(synthetic_frames([i // 2 for i in range(40)]))

    def sample(_path, **options):
        calls.append({**options, "exclude": list(options.get("exclude", ()))})
        return (25, [(0, still)]) if len(calls) == 1 else (25, [(100, moving)])

    monkeypatch.setattr("vidutils.vhs.vhs_ffmpeg_plan.sample_luma_windows", sample)
    monkeypatch.setattr("vidutils.vhs.vhs_ffmpeg_plan.analyze_crop_video", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("vidutils.vhs.vhs_ffmpeg_plan._source_sar", lambda _path: None)
    stages = []
    result = analyze_video(Path("capture.mkv"), seed=4, progress=stages.append)
    assert len(calls) == 2
    assert calls[1]["exclude"] == [(0, 20)]
    assert calls[1]["seed"] == 5
    assert (result.cadence_frames, result.cadence_windows, result.cadence_extra_windows) == (40, 2, 1)
    assert result.cadence.kind == "progressive"
    assert result.cadence.window_counts == {"leave as-is": 1}
    assert result.cadence_replaced_windows == 1
    assert stages == [
        "Sampling video cadence",
        "Sampling extra cadence windows (1 of 3)",
        "Measuring crop and subtitle boundaries",
        "Checking audio channels",
    ]


def test_inconclusive_cadence_stops_after_three_extra_rounds(monkeypatch):
    calls = []
    still = list(synthetic_frames([0] * 40))

    def sample(_path, **options):
        start = len(calls) * 100
        assert list(options.get("exclude", ())) == [(i, i + 20) for i in range(0, start, 100)]
        calls.append(options["seed"])
        return 25, [(start, still)]

    monkeypatch.setattr("vidutils.vhs.vhs_ffmpeg_plan.sample_luma_windows", sample)
    monkeypatch.setattr("vidutils.vhs.vhs_ffmpeg_plan.analyze_crop_video", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("vidutils.vhs.vhs_ffmpeg_plan._source_sar", lambda _path: None)
    result = analyze_video(Path("capture.mkv"), seed=4)
    assert calls == [4, 5, 6, 7]
    assert (result.cadence_windows, result.cadence_extra_windows) == (4, 3)
    assert result.cadence.action.startswith("inconclusive")
    assert result.cadence_replaced_windows == 0


@pytest.mark.parametrize(("bottom_first", "order"), [(False, "tff"), (True, "bff")])
def test_fieldmatch_precedes_crop(bottom_first, order):
    cadence = recommendation([(i + 1) // 2 for i in range(40)], bottom_first=bottom_first)
    result = build_video_parameters(crop(), cadence)
    assert result.filters[0] == f"fieldmatch=order={order}:combmatch=full"
    assert result.filters[1] == "bwdif=mode=send_frame:parity=auto:deint=interlaced"
    assert result.filters[2].startswith("crop=")
    assert not result.doubles_frame_rate


def test_deinterlacing_review_requires_override_and_can_keep_cuda_cleanup():
    cadence = recommendation(list(range(40)))
    assert not build_video_parameters(crop(), cadence).args
    result = build_video_parameters(crop(), cadence, treatment="deinterlace", cuda_cleanup=True)
    assert result.filters[0].startswith("bwdif=mode=send_field")
    assert result.filters[2:4] == ("format=nv12", "hwupload_cuda")
    assert result.filters[-1].startswith("bilateral_cuda=")
    source = Path("Capture.mkv")
    assert customer_output_path(source, result, 25).name == "Capture_CUSTOMER_50p.mp4"
    assert customer_output_path(source, result, 30000 / 1001).name == "Capture_CUSTOMER_59.94p.mp4"
    assert customer_output_path(source, result).name == "Capture_CUSTOMER_field_rate.mp4"


def test_detelecine_candidate_has_no_automatic_filter():
    pattern = [i % 40 for i in range(48) for _ in range(3 - i % 2)]
    cadence = recommendation(pattern)
    assert not build_video_parameters(crop(), cadence).args
    verified = build_video_parameters(crop(), cadence, treatment="detelecine")
    assert verified.filters == (
        "fieldmatch=order=auto:combmatch=full",
        "bwdif=mode=send_frame:parity=auto:deint=interlaced",
        "decimate=cycle=5",
        "crop=706:564:2:0:exact=1",
    )
