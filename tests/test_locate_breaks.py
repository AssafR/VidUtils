import argparse

from vidutils.cli import locate_breaks as locate_breaks_cli
from pathlib import Path
from io import StringIO
from types import SimpleNamespace

import numpy as np
import pytest

import vidutils.breaks.locate_breaks as locate_breaks
from vidutils.core.time_utils import parse_duration
from vidutils.core.utils import EtaTqdm, calculate_mse_between_frames


@pytest.mark.parametrize(
    ("value", "expected"),
    [("25:30", 1530.0), ("1:02:03.5", 3723.5), ("12.25", 12.25)],
)
def test_parse_duration(value: str, expected: float) -> None:
    assert parse_duration(value) == expected


@pytest.mark.parametrize(
    "value", ["", "1:60", "1:2:60", "-1", "1:2:3:4", "nan", "inf"]
)
def test_parse_duration_rejects_invalid_values(value: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        parse_duration(value)


def test_format_clock_omits_fractional_seconds() -> None:
    assert locate_breaks.format_clock(551.6600000000001) == "00:09:12"


def test_match_interval_seconds_uses_previous_match_or_video_start() -> None:
    reference = Path("reference.png")
    matches = [
        locate_breaks.ReferenceMatch(10.0, reference, 1.0),
        locate_breaks.ReferenceMatch(35.0, reference, 1.0),
    ]

    assert locate_breaks.match_interval_seconds(matches[:0], 10.0) == 10.0
    assert locate_breaks.match_interval_seconds(matches, 50.0) == 15.0


def test_shift_tolerant_mse_checks_all_vertical_horizontal_offsets() -> None:
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    reference = np.zeros((8, 8, 3), dtype=np.uint8)
    reference[0, 0, 0] = 1

    def distance(_frame: np.ndarray, shifted_reference: np.ndarray) -> float:
        return 0.0 if shifted_reference[1, 2, 0] == 1 else 10.0

    assert locate_breaks.calculate_shift_tolerant_mse(
        frame, reference, 0, distance_method=distance
    ) == 10.0
    assert locate_breaks.calculate_shift_tolerant_mse(
        frame, reference, 3, distance_method=distance
    ) == 0.0


def test_shift_tolerant_mse_checks_negative_offsets() -> None:
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    reference = np.zeros((8, 8, 3), dtype=np.uint8)
    reference[0, 0, 0] = 1

    def distance(_frame: np.ndarray, shifted_reference: np.ndarray) -> float:
        return 0.0 if shifted_reference[7, 7, 0] == 1 else 10.0

    assert locate_breaks.calculate_shift_tolerant_mse(
        frame, reference, 1, distance_method=distance
    ) == 0.0


def test_bounded_luminance_matching_reduces_brightness_difference() -> None:
    reference = np.arange(64 * 64, dtype=np.uint8).reshape(64, 64)
    reference = np.repeat(reference[:, :, None], 3, axis=2)
    frame = np.clip(reference.astype(np.float32) * 0.8 + 18, 0, 255).astype(np.uint8)

    raw = calculate_mse_between_frames(frame, reference)
    bounded = calculate_mse_between_frames(
        frame,
        reference,
        bounded_normalize_luminance=True,
    )

    assert bounded < raw


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (1745.84, "00:29:05.840"),
        (59.9999, "00:01:00.000"),
        (3600.0, "01:00:00.000"),
    ],
)
def test_format_cut_timestamp(seconds: float, expected: str) -> None:
    assert locate_breaks.format_cut_timestamp(seconds) == expected


def test_default_cuts_file_path_uses_video_stem_and_directory(
    tmp_path: Path,
) -> None:
    video = tmp_path / "recording.part.mkv"

    assert locate_breaks.default_cuts_file_path(video) == (
        tmp_path / "recording.part.cuts.txt"
    )


def test_main_writes_cut_points_to_custom_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    video = tmp_path / "source.mkv"
    reference = tmp_path / "reference.png"
    alternate_reference = tmp_path / "reference-alt.png"
    literal_reference = tmp_path / "other.png"
    video.touch()
    reference.touch()
    alternate_reference.touch()
    literal_reference.touch()
    (tmp_path / "reference-directory.png").mkdir()
    match = locate_breaks.ReferenceMatch(
        timestamp_s=1745.84,
        reference=reference,
        distance=181.43,
    )
    second_match = locate_breaks.ReferenceMatch(
        timestamp_s=3428.043,
        reference=reference,
        distance=181.52,
    )
    custom_cuts_file = tmp_path / "custom-cuts.txt"

    def find_matches(_video, references, *, on_match, **_kwargs):
        assert references == [alternate_reference, reference, literal_reference]
        on_match(match)
        assert custom_cuts_file.read_text(encoding="utf-8") == "00:29:05.840\n"
        on_match(second_match)
        assert custom_cuts_file.read_text(encoding="utf-8") == (
            "00:29:05.840\n00:57:08.043\n"
        )
        return [match, second_match]

    monkeypatch.setattr(
        locate_breaks,
        "find_reference_matches",
        find_matches,
    )

    assert locate_breaks_cli.main(
        [
            str(video),
            "--reference",
            str(tmp_path / "reference*.png"),
            "--reference",
            str(literal_reference),
            "--skip-ahead",
            "25:30",
            "--cuts-file",
            str(custom_cuts_file),
        ]
    ) == 0

    assert custom_cuts_file.read_text(encoding="utf-8") == (
        "00:29:05.840\n00:57:08.043\n"
    )
    assert "Cut points written to:" in capsys.readouterr().out


def test_main_creates_empty_cut_file_when_no_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "source.mkv"
    reference = tmp_path / "reference.png"
    video.touch()
    reference.touch()
    monkeypatch.setattr(
        locate_breaks,
        "find_reference_matches",
        lambda *_args, **_kwargs: [],
    )

    assert locate_breaks_cli.main(
        [
            str(video),
            "--reference",
            str(reference),
            "--skip-ahead",
            "25:30",
        ]
    ) == 0

    assert (tmp_path / "source.cuts.txt").read_text(encoding="utf-8") == ""


def test_main_requires_overwrite_for_existing_cuts_file(
    tmp_path: Path, capsys
) -> None:
    video = tmp_path / "source.mkv"
    reference = tmp_path / "reference.png"
    video.touch()
    reference.touch()
    cuts_file = tmp_path / "source.cuts.txt"
    cuts_file.write_text("10.000000\n", encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        locate_breaks_cli.main(
            [
                str(video),
                "--reference",
                str(reference),
                "--skip-ahead",
                "25:30",
            ]
        )

    assert error.value.code == 2
    assert cuts_file.read_text(encoding="utf-8") == "10.000000\n"
    assert "use --overwrite to replace it" in capsys.readouterr().err


def test_progress_bar_format_pads_time_to_duration_width() -> None:
    bar_format = locate_breaks.progress_bar_format(13899.243)

    assert "{percentage:4.1f}%" in bar_format
    assert "{n:05.0f}/{total:05.0f}s" in bar_format


def test_eta_tqdm_advances_skipped_progress_without_reporting_eta() -> None:
    output = StringIO()
    progress = EtaTqdm(
        total=2000,
        file=output,
        mininterval=0,
        bar_format="{n:.0f}{postfix}",
    )
    progress.set_postfix(cut="00:00:10")
    progress.advance_skipped(1530, refresh=False)
    progress.set_postfix(cut="00:00:10", skip="00:25:40")
    assert progress.last_print_n == progress.n
    assert progress.miniters == 1
    progress.close()

    assert progress.n == 1530
    assert "eta=" not in output.getvalue()
    assert "skip=00:25:40" in output.getvalue()


def test_eta_tqdm_closes_when_progress_overshoots_total() -> None:
    output = StringIO()
    progress = EtaTqdm(
        total=100,
        file=output,
        mininterval=0,
        bar_format="{percentage:4.1f}%|{n:03.0f}/{total:03.0f}",
    )
    progress.update(101)
    progress.close()

    assert progress.n == 100
    assert "100.0%|100/100" in output.getvalue()


@pytest.mark.parametrize(
    ("window_options", "file_duration_s", "expected_cuts"),
    [
        ({}, 34.0, [4.0]),
        ({}, 33.5, []),
        ({"min_tail_s": None}, 4.01, [4.0]),
        ({"match_window_s": 0.0}, 34.0, [0.0, 2.5]),
    ],
)
@pytest.mark.parametrize("reference_order", ["exact", "adaptive"])
def test_find_reference_matches_skips_forward_from_each_match(
    monkeypatch: pytest.MonkeyPatch, tmp_path, window_options, file_duration_s,
    expected_cuts, reference_order,
) -> None:
    import av

    stream = SimpleNamespace(time_base=0.5, start_time=10, duration=9)
    frames = [
        SimpleNamespace(
            pts=pts,
            to_ndarray=lambda value=value, **_: np.full(
                (1, 1, 3), value, dtype=np.uint8
            ),
        )
        for pts, value in (
            (10, 0),
            (11, 1),
            (12, 2),
            (13, 3),
            (14, 4),
            (15, 5),
            (16, 6),
            (17, 7),
            (18, 8),
        )
    ]

    class Container:
        streams = SimpleNamespace(video=[stream])
        duration = round(file_duration_s * av.time_base)
        seek_calls = []

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def decode(self, _stream):
            return iter(frames)

        def seek(self, target_pts, **kwargs):
            self.seek_calls.append((target_pts, kwargs))

    class Progress:
        def __init__(self, **kwargs) -> None:
            self.total = kwargs["total"]
            self.n = 0.0
            self.postfixes = []
            self.options = kwargs

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def update(self, amount: float) -> None:
            self.n += amount

        def advance_skipped(self, amount: float, *, refresh=True) -> None:
            self.n += amount

        def set_postfix(self, **values) -> None:
            self.postfixes.append(values)

        def refresh(self) -> None:
            pass

    progress = Progress(total=None)

    def create_progress(**kwargs):
        progress.total = kwargs["total"]
        progress.options = kwargs
        return progress

    monkeypatch.setattr(av, "open", lambda *_: Container())
    monkeypatch.setattr(locate_breaks, "EtaTqdm", create_progress)
    references = [Path("first.png"), Path("second.png"), Path("reference.png")]
    monkeypatch.setattr(
        locate_breaks,
        "_load_reference_bgr",
        lambda path: np.full((1, 1, 3), references.index(path), dtype=np.uint8),
    )
    reported_matches = []
    stats_path = tmp_path / "stats.json"
    matches = locate_breaks.find_reference_matches(
        Path("video.mkv"),
        references,
        skip_ahead_s=2.0,
        mse_threshold=0.5,
        sample_interval_s=0.5,
        max_matches=2,
        on_match=reported_matches.append,
        reference_order=reference_order,
        reference_stats=stats_path,
        distance_method=lambda image, reference: (
            0.0 if reference[0, 0, 0] == 2 and image[0, 0, 0] in (0, 5, 8)
            else 1.0
        ),
        **window_options,
    )

    assert [match.timestamp_s for match in matches] == expected_cuts
    assert reported_matches == matches
    assert all(match.reference == references[2] for match in matches)
    counts = locate_breaks.read_reference_stats(stats_path)
    assert counts == (
        {str(references[2].resolve()): len(expected_cuts)} if expected_cuts else {}
    )
    if "match_window_s" not in window_options:
        assert Container.seek_calls == []
        return

    assert progress.total == 4.5
    assert progress.n == 2.5
    assert progress.options["desc"] == "Scanning"
    assert progress.options["bar_format"].count("{bar:16}") == 1
    assert "{rate_fmt}" not in progress.options["bar_format"]
    assert progress.postfixes[-1]["hits"] == 2
    assert Container.seek_calls == [
        (14, {"backward": True, "any_frame": False, "stream": stream})
    ]
    assert any(
        postfix["now"] == "00:00:02"
        and postfix["cut"] == "00:00:00"
        and postfix["skip"] == "00:00:02"
        for postfix in progress.postfixes
    )
    assert any(
        postfix["seeking"] == "00:00:01 -> 00:00:02"
        for postfix in progress.postfixes
        if "seeking" in postfix
    )


def test_find_reference_matches_rejects_nonpositive_skip() -> None:
    with pytest.raises(ValueError, match="skip_ahead_s"):
        locate_breaks.find_reference_matches(
            Path("video.mkv"), [Path("reference.png")], skip_ahead_s=0.0
        )


def test_find_reference_matches_rejects_negative_start() -> None:
    with pytest.raises(ValueError, match="start_at_s"):
        locate_breaks.find_reference_matches(
            Path("video.mkv"),
            [Path("reference.png")],
            skip_ahead_s=1.0,
            start_at_s=-1.0,
        )
