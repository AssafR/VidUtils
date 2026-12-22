from types import SimpleNamespace

from vidutils.crop.crop_area_detection import CropAnalysis, EdgeAnalysis
from vidutils.vhs.interlacing_recommendation import InterlacingRecommendation
from vidutils.cli.vhs_convert import main
from vidutils.vhs.vhs_ffmpeg_plan import VideoAnalysis, build_preview_command, format_cmd_command, plan_delivery


def stub_analysis(monkeypatch, *, decided=True):
    crop = CropAnalysis(720, 576, {
        name: EdgeAnalysis(depth, depth, (), None, None, 0, "detected", None)
        for name, depth in zip(("left", "right", "top", "bottom"), (3, 13, 0, 12))
    })
    cadence = InterlacingRecommendation(
        "mixed evidence" if decided else "inconclusive",
        {"leave as-is": 3, "deinterlace candidate": 5, "inconclusive": 4}
        if decided else {"inconclusive": 12},
    )
    evidence = VideoAnalysis(crop, cadence, 612, 12, None, source_fps=25)
    monkeypatch.setattr("vidutils.vhs.vhs_convert.analyze_video", lambda *args, **kwargs: evidence)
    return evidence


def test_cli_reports_then_runs_exact_shared_plan(tmp_path, monkeypatch, capsys):
    evidence = stub_analysis(monkeypatch)
    source = tmp_path / "Buffy capture.mkv"
    source.touch()
    expected = plan_delivery(source, evidence, mkv=True, hevc=True)

    def run(command, *, check):
        report = capsys.readouterr().out
        assert "5 of 8 decisive windows" in report
        assert "FFmpeg command (Command Prompt)" in report
        preview = format_cmd_command(build_preview_command(expected.command))
        assert report.index(preview) < report.index("FFmpeg command (Command Prompt)")
        assert command == expected.command and not check
        return SimpleNamespace(returncode=3)

    monkeypatch.setattr("vidutils.vhs.vhs_convert.subprocess.run", run)
    assert main([str(source), "--mkv", "--265"]) == 3
    assert "FFmpeg exited with status 3" in capsys.readouterr().err


def test_cli_never_runs_for_dry_run_or_unresolved_cadence(tmp_path, monkeypatch, capsys):
    source = tmp_path / "capture.mkv"
    source.touch()

    def unexpected(*args, **kwargs):
        raise AssertionError("FFmpeg was started")

    monkeypatch.setattr("vidutils.vhs.vhs_convert.subprocess.run", unexpected)
    stub_analysis(monkeypatch)
    assert main([str(source), "--dry-run"]) == 0
    assert "FFmpeg command" in capsys.readouterr().out
    stub_analysis(monkeypatch, decided=False)
    assert main([str(source)]) == 2
    assert "FFmpeg was not run" in capsys.readouterr().out


def test_review_batch_expands_patterns_and_continues_after_failure(tmp_path, monkeypatch, capsys):
    for name in ("clip 1.mkv", "clip 2.mkv", "clip 1_CUSTOMER.mkv"):
        (tmp_path / name).touch()
    calls = []

    def convert(source, args):
        calls.append((source.name, args.mkv, args.hevc, args.cq,
                      args.cuda_cleanup, args.snap_size, args.dry_run))
        if len(calls) == 1:
            return 2, ("Planning failed", "", "", "", ""), {"deinterlace candidate": 3}
        return 0, ("Keep frames", "Mono (R)", "704x568", "4/12/0/8", ""), {
            "leave as-is": 4, "inconclusive": 2,
        }

    monkeypatch.setattr("vidutils.vhs.vhs_convert._convert_one", convert)
    assert main([str(tmp_path / "*.mkv"), "--cuda-cleanup", "--snap-size"],
                review_defaults=True) == 2
    assert calls == [
        ("clip 1.mkv", True, True, 26, True, True, True),
        ("clip 2.mkv", True, True, 26, True, True, True),
    ]
    report = capsys.readouterr().out
    assert f"{'-' * 72}\n[1/2] {tmp_path / 'clip 1.mkv'}" in report
    assert f"{'-' * 72}\n[2/2] {tmp_path / 'clip 2.mkv'}" in report
    assert "1 succeeded, 1 need attention" in report
    header, _, first, second, totals = report.splitlines()[-5:]
    assert totals == ("Combined cadence votes (9 windows): 4 leave as-is, "
                      "3 deinterlace candidate, 2 inconclusive.")
    assert first.startswith("clip 1.mkv  Planning failed")
    assert first.index("exit 2") == header.index("Status")
    assert second.startswith("clip 2.mkv  Keep frames")
    for label, value in (("Audio", "Mono (R)"), ("Size", "704x568"), ("Crop", "4/12/0/8")):
        assert second.index(value) == header.index(label)


def test_non_interactive_app_dispatches_without_starting_tk(monkeypatch):
    from vidutils.cli.vhs_review import main as review

    calls = []
    monkeypatch.setattr("vidutils.cli.vhs_convert.main",
                        lambda argv, **kw: calls.append((argv, kw)) or 0)
    assert review(["--non-interactive", "clip*.mkv", "--no-mkv", "--264", "--encode"]) == 0
    assert calls == [(["clip*.mkv", "--no-mkv", "--264", "--encode"], {"review_defaults": True})]


def test_batch_shows_a_separate_scanning_bar_for_each_file(tmp_path, monkeypatch, capsys):
    evidence = stub_analysis(monkeypatch)
    for name in ("one.mkv", "two.mkv"):
        (tmp_path / name).touch()
    bars = []

    class Bar:
        def __init__(self, *, desc, **_):
            self.name = desc
            self.n = 0
            self.stages = []
            bars.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def set_postfix_str(self, stage, **_):
            self.stages.append(stage)

        def update(self, amount):
            self.n += amount

    def inspect(_source, *, scan_progress, **_):
        scan_progress("Cadence", .25)
        scan_progress("Crop", .85)
        scan_progress("Audio", .99)
        scan_progress("Complete", 1)
        return evidence

    monkeypatch.setattr("vidutils.vhs.vhs_convert.tqdm", Bar)
    monkeypatch.setattr("vidutils.vhs.vhs_convert.analyze_video", inspect)
    assert main([str(tmp_path / "*.mkv")], review_defaults=True) == 0
    summary = capsys.readouterr().out.split("Batch finished.")[1]
    assert "one.mkv  Deinterlace 2x  Encode AAC  706x564  2/12/0/12" in summary
    assert "two.mkv  Deinterlace 2x  Encode AAC  706x564  2/12/0/12" in summary
    assert [(bar.name, bar.n, bar.stages) for bar in bars] == [
        (name, 100, ["Cadence", "Crop", "Audio", "Complete"])
        for name in ("one.mkv", "two.mkv")
    ]
