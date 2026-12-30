import pytest
from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

from vidutils.vhs.pal_cadence_probe import (
    _window_starts, measure_field_window, measure_sampled_windows, sample_luma_windows,
    presentation_fps, synthetic_frames, write_trace,
)
from vidutils.vhs.summarize_cadence_trace import summarize


@pytest.mark.parametrize("nominal,guessed,measured,expected", [
    (693350 / 27733, Fraction(25), Fraction(25), Fraction(25)),
    (25, Fraction(693350, 27733), Fraction(25), Fraction(25)),
    (29.971, Fraction(30000, 1001), Fraction(30000, 1001), Fraction(30000, 1001)),
    (30, Fraction(30000, 1001), Fraction(30000, 1001), Fraction(30000, 1001)),
    (30000 / 1001, Fraction(30), Fraction(30), Fraction(30)),
    (30, Fraction(30000, 1001), Fraction(30), Fraction(30)),
    (29.97, Fraction(30), Fraction(2997, 100), Fraction(2997, 100)),
    (30000 / 1001, Fraction(30), Fraction(30000, 1001), Fraction(30000, 1001)),
    (31, Fraction(30000, 1001), Fraction(30000, 1001), Fraction(30000, 1001)),
    (31, Fraction(30000, 1001), Fraction(31), Fraction(31)),
    (25, Fraction(50), Fraction(25), Fraction(25)),
    (31, Fraction(30000, 1001), None, Fraction(31)),
])
def test_presentation_rate_requires_timestamp_support(monkeypatch, nominal, guessed, measured, expected):
    stream = SimpleNamespace(guessed_rate=guessed)
    # Tape 28's NTSC segment opens at 0, 2, 35, 68, 102 ms.
    times = [0] + [2 + round(i * 1000 / measured) if measured else 0 for i in range(90)]
    frames = [SimpleNamespace(pts=t, time_base=Fraction(1, 1000)) for t in times]
    container = SimpleNamespace(streams=SimpleNamespace(video=[stream]), decode=lambda _: iter(frames))
    monkeypatch.setattr("vidutils.vhs.pal_cadence_probe.av.open", lambda _: nullcontext(container))
    assert presentation_fps("capture.mkv", nominal) == pytest.approx(float(expected))


def test_extra_windows_avoid_prior_windows():
    first = _window_starts(1200, 4, 51, 0)
    ranges = [(start, start + 51) for start in first]
    extra = _window_starts(1200, 4, 51, 1, ranges)
    assert len(extra) == 4
    assert all(start + 51 <= lo or start >= hi for start in extra for lo, hi in ranges)
    assert _window_starts(40, 4, 51, 1, [(0, 40)]) == []


def test_sampled_windows_preserve_indices_and_reset_pairing():
    clip = Path(__file__).resolve().parents[1] / "data" / "Jeremiah - VHS tilt band example 1.mkv"
    fps, windows = sample_luma_windows(clip, count=3, length=21, seed=3)
    starts = [start for start, _ in windows]
    assert len(starts) == 3
    assert all(b - a >= 21 for a, b in zip(starts, starts[1:]))
    rows = list(measure_sampled_windows(windows, fps=fps))
    assert len(rows) == 63
    assert [row["frame"] for row in rows if "even_delta" not in row] == starts
    assert all(row["nominal_seconds"] == row["frame"] / fps for row in rows)


@pytest.mark.parametrize("bottom_first", [False, True])
def test_two_two_has_consistently_cleaner_within_frame_weaves(bottom_first):
    rows = list(measure_field_window(synthetic_frames(
        [i // 2 for i in range(40)], bottom_first=bottom_first
    )))[1:]
    assert all(row["within"] < min(row["top_first_cross"], row["bottom_first_cross"])
               for row in rows)
    assert all(row["even_delta"] > 0 and row["odd_delta"] > 0 for row in rows)


def test_same_parity_deltas_recover_known_repeat_positions():
    pattern = [i for i in range(16) for _ in range(3 - i % 2)]
    rows = list(measure_field_window(synthetic_frames(pattern)))
    for i, row in enumerate(rows[1:], start=1):
        assert (row["even_delta"] == 0) == (pattern[2 * i] == pattern[2 * i - 2])
        assert (row["odd_delta"] == 0) == (pattern[2 * i + 1] == pattern[2 * i - 1])


@pytest.mark.parametrize("bottom_first", [False, True])
def test_shifted_two_two_pairs_across_frame_boundary(bottom_first):
    rows = list(measure_field_window(synthetic_frames(
        [(i + 1) // 2 for i in range(40)], bottom_first=bottom_first
    )))[1:]
    best = "bottom_first_cross" if bottom_first else "top_first_cross"
    other = "top_first_cross" if bottom_first else "bottom_first_cross"
    assert all(row[best] < min(row["within"], row[other]) for row in rows)


def test_field_rate_and_static_controls():
    moving = list(measure_field_window(synthetic_frames(list(range(40)))))[1:]
    static = list(measure_field_window(synthetic_frames([0] * 40)))[1:]
    assert all(row["even_delta"] > 0 and row["odd_delta"] > 0 for row in moving)
    assert all(row["within"] > still["within"] for row, still in zip(moving, static))
    assert all(row["even_delta"] == row["odd_delta"] == 0 for row in static)


@pytest.mark.parametrize("repeated", [True, False])
def test_trace_summary_distinguishes_repeat_cadence(tmp_path, capsys, repeated):
    pattern = ([i for i in range(48) for _ in range(3 - i % 2)] if repeated
               else [(i + 1) // 2 for i in range(120)])
    path = tmp_path / "control.csv"
    frames = synthetic_frames([instant % 40 for instant in pattern])
    write_trace(path, measure_field_window(frames))
    summarize(path, 2)
    assert (f"3:2-like windows among 1 qualified 50-transition windows: "
            f"{int(repeated)}") in capsys.readouterr().out
