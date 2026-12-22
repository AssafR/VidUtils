from vidutils.cli import cut_video_blocks as cut_video_blocks_cli
from contextlib import contextmanager
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

import vidutils.breaks.cut_video_blocks as cut_video_blocks
from vidutils.core.utils import snap_ranges_to_keyframes


def test_targeted_keyframe_seeks_match_full_scan(monkeypatch):
    timestamps = [0, 10, 20, 30, 40]
    stream = SimpleNamespace(time_base=1)
    seeks = []

    def seek(offset, **kwargs):
        seeks.append(offset)

    def demux(_stream):
        start = max(time for time in timestamps if time <= seeks[-1])
        return (
            SimpleNamespace(pts=time, is_keyframe=True)
            for time in timestamps if time >= start
        )

    @contextmanager
    def open_video(_path):
        yield SimpleNamespace(
            streams=SimpleNamespace(video=[stream]), seek=seek, demux=demux
        )

    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=open_video))
    ranges = [(3, 14), (16, 33), (43, 52)]
    keyframes = cut_video_blocks.seek_block_keyframes(Path("test.mkv"), ranges, 50)
    assert snap_ranges_to_keyframes(
        ranges, keyframes, video_duration_s=50
    ) == snap_ranges_to_keyframes(ranges, timestamps, video_duration_s=50)
    assert seeks == [3, 14, 33, 43]


@pytest.fixture(autouse=True)
def mock_keyframe_process(monkeypatch):
    @contextmanager
    def popen(command, *, stdout, stderr, text):
        result = cut_video_blocks.subprocess.run(command, check=False)
        stderr.write(result.stderr)
        yield SimpleNamespace(
            stdout=iter(result.stdout.splitlines()),
            wait=lambda: result.returncode,
        )

    monkeypatch.setattr(cut_video_blocks.subprocess, "Popen", popen)


def test_keyframe_scan_reports_timestamp_progress(monkeypatch, capsys):
    def run(command, **kwargs):
        return SimpleNamespace(returncode=0, stdout="20\n10\n", stderr="")

    monkeypatch.setattr(cut_video_blocks.subprocess, "run", run)
    monkeypatch.setattr(cut_video_blocks, "monotonic", iter([0, 2, 2, 2]).__next__)

    assert cut_video_blocks.read_video_keyframes(
        Path("example.mkv"), "ffprobe", video_duration_s=40
    ) == [10, 20]
    assert "Scanning keyframes: ~50% (00:00:20 / 00:00:40)" in capsys.readouterr().out


def test_read_cut_points_accepts_timestamp_and_legacy_seconds_formats(
    tmp_path: Path,
) -> None:
    cuts_file = tmp_path / "video.cuts.txt"
    cuts_file.write_text(
        "\ufeff00:00:10.000\n1745.840\n00:57:08.043\n",
        encoding="utf-8",
    )

    assert cut_video_blocks.read_cut_points(cuts_file) == [
        10.0,
        1745.84,
        3428.043,
    ]


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("00:00:20.000\n00:00:10.000\n", "strictly increasing"),
        ("00:00:10.000\nnot-a-time\n", "invalid cut timestamp"),
    ],
)
def test_read_cut_points_rejects_bad_entries(
    tmp_path: Path, contents: str, message: str
) -> None:
    cuts_file = tmp_path / "video.cuts.txt"
    cuts_file.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        cut_video_blocks.read_cut_points(cuts_file)


def test_build_block_ranges_expands_with_safety_and_clamps_start() -> None:
    assert cut_video_blocks.build_block_ranges(
        [10.0, 20.0, 30.0], safety_s=2.0
    ) == [(0.0, 12.0), (8.0, 22.0), (18.0, 32.0)]
    assert cut_video_blocks.build_block_ranges(
        [10.0, 20.0], safety_s=15.0
    ) == [(0.0, 25.0), (0.0, 35.0)]
    assert cut_video_blocks.build_block_ranges(
        [10.0, 20.0], video_duration_s=40.0
    ) == [(0.0, 10.0), (10.0, 20.0), (20.0, 40.0)]


@pytest.mark.parametrize("cut_points", [[42.0], [0.0, 42.0]])
def test_build_block_ranges_includes_video_start(cut_points) -> None:
    assert cut_video_blocks.build_block_ranges(
        cut_points, video_duration_s=120.0
    ) == [(0.0, 42.0), (42.0, 120.0)]


def test_snap_block_ranges_to_surrounding_keyframes() -> None:
    assert snap_ranges_to_keyframes(
        [(8.0, 22.0), (18.0, 32.0)],
        [0.0, 10.0, 20.0, 30.0, 40.0],
        video_duration_s=40.0,
    ) == [(0.0, 30.0), (10.0, 40.0)]


def test_block_cutter_uses_shared_default_cuts_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    video = tmp_path / "recording.part.mkv"
    video.touch()
    cuts_file = tmp_path / "recording.part.cuts.txt"
    cuts_file.write_text("00:00:10.000\n00:00:20.000\n", encoding="utf-8")
    monkeypatch.setattr(cut_video_blocks.shutil, "which", lambda name: name)
    def run(command: list[str], **_kwargs):
        if "-show_entries" in command:
            return SimpleNamespace(returncode=0, stdout="30\n", stderr="")
        pytest.fail("dry run must not invoke ffmpeg")

    monkeypatch.setattr(cut_video_blocks.subprocess, "run", run)

    assert cut_video_blocks_cli.main([str(video), "--dry-run"]) == 0

    assert "recording.part_00.mkv" in capsys.readouterr().out


def test_build_ffmpeg_command_includes_stream_copy_stabilization_options() -> None:
    command = cut_video_blocks.build_ffmpeg_command(
        Path("source.ts"),
        Path("source_00.mkv"),
        8.0,
        22.0,
        overwrite=False,
        aac_adts_filter=True,
    )

    assert command[:13] == [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-stats",
        "-n",
        "-ss",
        "8.000000",
        "-t",
        "14.000000",
        "-fflags",
        "+genpts",
        "-err_detect",
    ]
    assert ["-map", "0"] == command[command.index("-map") : command.index("-map") + 2]
    assert ["-c", "copy"] == command[command.index("-c") : command.index("-c") + 2]
    assert ["-bsf:a", "aac_adtstoasc"] == command[
        command.index("-bsf:a") : command.index("-bsf:a") + 2
    ]
    assert command[-1] == "source_00.mkv"


def test_mpeg2_preroll_preserves_requested_end_and_skips_zero_start() -> None:
    source = Path("source.mkv")
    output = Path("block.mkv")
    command = cut_video_blocks.build_ffmpeg_command(
        source, output, 2519.48, 2529.48, overwrite=False, dts_preroll=True
    )
    assert command[command.index("-ss") + 1] == "2516.480000"
    input_index = command.index("-i")
    assert command[input_index + 2:input_index + 6] == [
        "-ss", "2.520000", "-t", "10.480000",
    ]
    first = cut_video_blocks.build_ffmpeg_command(
        source, output, 0, 10, overwrite=False, dts_preroll=True
    )
    assert "-ss" not in first
    assert first[first.index("-t") + 1] == "10.000000"


def test_main_dry_run_shows_adjacent_blocks_and_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    video = tmp_path / "recording.mkv"
    video.touch()
    video.with_suffix(".cuts.txt").write_text(
        "00:00:10.000\n00:00:20.000\n00:00:30.000\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        cut_video_blocks.shutil, "which", lambda name: name
    )
    def run(command: list[str], **_kwargs):
        if "-show_entries" in command:
            stdout = (
                "0\n10\n20\n30\n40\n"
                if "frame=best_effort_timestamp_time" in command
                else "40\n"
            )
            return SimpleNamespace(returncode=0, stdout=stdout, stderr="")
        pytest.fail("dry run must not invoke ffmpeg")

    monkeypatch.setattr(cut_video_blocks.subprocess, "run", run)

    assert cut_video_blocks_cli.main(
        [str(video), "--safety", "2", "--dry-run"]
    ) == 0

    output = capsys.readouterr().out
    assert "recording_00.mkv" in output
    assert "recording_01.mkv" in output
    assert "recording_02.mkv" in output
    assert "recording_03.mkv" in output
    assert "00:00:00 to 00:00:20" in output
    assert "00:00:00 to 00:00:30" in output
    assert "00:00:10 to 00:00:40" in output
    assert "00:00:20 to 00:00:40" in output
    assert not (tmp_path / "recording_00.mkv").exists()


def test_main_runs_ffmpeg_for_each_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "recording.mkv"
    video.touch()
    custom_cuts_file = tmp_path / "custom-list.txt"
    custom_cuts_file.write_text(
        "00:00:10.000\n00:00:20.000\n00:00:30.000\n",
        encoding="utf-8",
    )
    commands: list[list[str]] = []

    def run(command: list[str], *, check: bool, **_kwargs):
        assert check is False
        if "-show_entries" in command:
            stdout = (
                "0\n10\n20\n30\n40\n"
                if "frame=best_effort_timestamp_time" in command
                else "40\n"
            )
            return SimpleNamespace(returncode=0, stdout=stdout, stderr="")
        commands.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(cut_video_blocks.shutil, "which", lambda name: name)
    monkeypatch.setattr(cut_video_blocks.subprocess, "run", run)

    assert cut_video_blocks_cli.main(
        [str(video), "--cuts-file", str(custom_cuts_file)]
    ) == 0

    assert len(commands) == 4
    assert "-ss" not in commands[0]
    assert commands[0][commands[0].index("-t") + 1] == "10.000000"
    assert commands[0][-1] == str(tmp_path / "recording_00.mkv")
    assert commands[1][-1] == str(tmp_path / "recording_01.mkv")
    assert commands[2][-1] == str(tmp_path / "recording_02.mkv")
    assert commands[3][commands[3].index("-ss") + 1] == "30.000000"
    assert commands[3][commands[3].index("-t") + 1] == "10.000000"
    assert commands[3][-1] == str(tmp_path / "recording_03.mkv")


def test_main_supports_one_based_output_indices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    video = tmp_path / "recording.mkv"
    video.touch()
    video.with_suffix(".cuts.txt").write_text(
        "00:00:10.000\n00:00:20.000\n",
        encoding="utf-8",
    )

    def run(command: list[str], **_kwargs):
        if "-show_entries" in command:
            return SimpleNamespace(returncode=0, stdout="30\n", stderr="")
        pytest.fail("one-based dry run must not invoke ffmpeg")

    monkeypatch.setattr(cut_video_blocks.shutil, "which", lambda name: name)
    monkeypatch.setattr(cut_video_blocks.subprocess, "run", run)

    assert cut_video_blocks_cli.main(
        [str(video), "--start-index", "1", "--dry-run"]
    ) == 0

    output = capsys.readouterr().out
    assert "recording_01.mkv" in output
    assert "recording_02.mkv" in output
    assert "recording_00.mkv" not in output
