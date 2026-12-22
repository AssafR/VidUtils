from vidutils.cli import rename_files as rename_files_cli
from pathlib import Path

import pytest

import vidutils.core.rename_files as rename_files


def test_example_renumbers_and_preserves_contents(tmp_path: Path) -> None:
    suffixes = ["00", "01_00", "01_01", "02", "03_00", "03_01", "04", "05", "06"]
    for suffix in suffixes:
        (tmp_path / f"Cassette China Beach Ep 25-32_{suffix}.mkv").write_text(suffix)

    assert rename_files_cli.main(["--files", str(tmp_path / "*.mkv"), "--start_from_1"]) == 0
    for number, suffix in enumerate(suffixes, 1):
        assert (tmp_path / f"Cassette China Beach Ep 25-32_{number:02d}.mkv").read_text() == suffix
    assert len(list(tmp_path.iterdir())) == len(suffixes)


def test_default_start_and_dry_run(tmp_path: Path, capsys) -> None:
    for suffix in ["02", "01_00"]:
        (tmp_path / f"clip_{suffix}.mkv").write_text(suffix)

    assert rename_files_cli.main(["--files", str(tmp_path / "*.mkv"), "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "clip_01_00.mkv -> " in output
    assert "clip_00.mkv" in output
    assert "clip_01.mkv" in output
    assert {path.name for path in tmp_path.iterdir()} == {"clip_02.mkv", "clip_01_00.mkv"}


def test_output_columns_align_in_preview_and_rename(tmp_path: Path, capsys) -> None:
    for number in range(12):
        suffix = f"{number:02d}_00" if number % 2 else f"{number:02d}"
        (tmp_path / f"clip_{suffix}.mkv").touch()
    args = ["--files", str(tmp_path / "*.mkv"), "--start_from_1"]

    assert rename_files_cli.main([*args, "--dry-run"]) == 0
    preview_lines = capsys.readouterr().out.splitlines()
    assert len(preview_lines) == 12
    assert len({line.index(" -> ") for line in preview_lines}) == 1

    assert rename_files_cli.main(args) == 0
    output_lines = capsys.readouterr().out.splitlines()
    assert output_lines[0] == "Rename plan:"
    rename_lines = output_lines[1:]
    assert len(rename_lines) == 24
    assert len({line.index(" -> ") for line in rename_lines}) == 1
    assert rename_lines[:12] == rename_lines[12:]


def test_custom_start_renames_through_99(tmp_path: Path) -> None:
    (tmp_path / "clip_00.mkv").write_text("first")
    (tmp_path / "clip_01_00.mkv").write_text("second")

    assert rename_files_cli.main(["--files", str(tmp_path / "*.mkv"), "--start_from", "98"]) == 0
    assert (tmp_path / "clip_98.mkv").read_text() == "first"
    assert (tmp_path / "clip_99.mkv").read_text() == "second"


def test_custom_start_rejects_invalid_values_without_renaming(tmp_path: Path, capsys) -> None:
    source = tmp_path / "clip_00.mkv"
    source.write_text("first")
    second = tmp_path / "clip_01.mkv"
    second.write_text("second")
    args = ["--files", str(tmp_path / "*.mkv"), "--start_from"]

    assert rename_files_cli.main([*args, "-1"]) == 1
    assert "nonnegative" in capsys.readouterr().err
    assert rename_files_cli.main([*args, "99"]) == 1
    assert "exceed two digits" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        rename_files_cli.main([*args, "2", "--start_from_1"])
    assert exc.value.code == 2
    assert source.read_text() == "first"
    assert second.read_text() == "second"


def test_existing_destination_rejected_without_changes(tmp_path: Path, capsys) -> None:
    source = tmp_path / "clip_01_00.mkv"
    destination = tmp_path / "clip_01.mkv"
    source.write_text("source")
    destination.write_text("unrelated")

    assert rename_files_cli.main(["--files", str(source), "--start_from_1"]) == 1
    assert "Destination already exists" in capsys.readouterr().err
    assert source.read_text() == "source"
    assert destination.read_text() == "unrelated"


def test_invalid_input_and_sequence_limit_leave_files_untouched(tmp_path: Path, capsys) -> None:
    unmatched = tmp_path / "clip.mkv"
    unmatched.touch()
    assert rename_files_cli.main(["--files", str(unmatched)]) == 1
    assert "Missing trailing" in capsys.readouterr().err

    unmatched.unlink()
    for number in range(100):
        (tmp_path / f"clip_{number:02}.mkv").touch()
    assert rename_files_cli.main(["--files", str(tmp_path / "*.mkv"), "--start_from_1"]) == 1
    assert "exceed two digits" in capsys.readouterr().err
    assert len(list(tmp_path.iterdir())) == 100


def test_interrupted_rename_preserves_staged_files(tmp_path: Path, monkeypatch, capsys) -> None:
    unchanged = tmp_path / "clip_00.mkv"
    unchanged.write_text("unchanged")
    original = tmp_path / "clip_01_00.mkv"
    original.write_text("content")
    destination = tmp_path / "clip_01.mkv"
    real_link = rename_files.os.link

    def conflicting_link(source, target):
        destination.write_text("new file")
        real_link(source, target)

    monkeypatch.setattr(rename_files.os, "link", conflicting_link)
    assert rename_files_cli.main(["--files", str(tmp_path / "*.mkv")]) == 1
    captured = capsys.readouterr()
    assert "Renaming stopped" in captured.err
    assert "1:" in captured.out
    staging_dirs = list(tmp_path.glob(".renumber-*"))
    assert len(staging_dirs) == 1
    assert (staging_dirs[0] / "1").read_text() == "content"
    assert unchanged.read_text() == "unchanged"
    assert destination.read_text() == "new file"
