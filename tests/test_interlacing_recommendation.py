import pytest

from vidutils.vhs.interlacing_recommendation import recommend_interlacing
from vidutils.vhs.pal_cadence_probe import measure_field_window, synthetic_frames


@pytest.mark.parametrize(("pattern", "bottom_first", "expected"), [
    ([i // 2 for i in range(40)], False, "leave as-is"),
    ([(i + 1) // 2 for i in range(40)], False, "field match (top-first"),
    ([(i + 1) // 2 for i in range(40)], True, "field match (bottom-first"),
    (list(range(40)), False, "review for deinterlacing"),
    ([0] * 40, False, "inconclusive"),
    ([i % 40 for i in range(48) for _ in range(3 - i % 2)], False,
     "review for detelecine"),
])
def test_synthetic_recommendations(pattern, bottom_first, expected):
    rows = measure_field_window(synthetic_frames(pattern, bottom_first=bottom_first))
    result = recommend_interlacing(rows)
    assert str(result).startswith(f"Interlacing recommendation: {expected}")


def test_conflicting_windows_require_segment_review():
    paired = list(measure_field_window(synthetic_frames([i // 2 for i in range(40)])))
    shifted = list(measure_field_window(synthetic_frames([(i + 1) // 2 for i in range(40)])))
    for row in shifted:
        row["frame"] += 100
    result = recommend_interlacing(paired + shifted)
    assert result.action.startswith("mixed")


def test_inconclusive_reasons_distinguish_static_and_ambiguous_motion():
    keys = dict(within=2, top_first_cross=2, bottom_first_cross=2, odd_delta=10)
    rows = [dict(keys, frame=i, even_delta=10) for i in range(50)]
    rows.extend(dict(keys, frame=i, even_delta=0, odd_delta=0) for i in range(50, 100))
    result = recommend_interlacing(rows)
    assert result.window_counts == {"inconclusive": 2}
    assert result.inconclusive_reasons == {
        "motion without a clear pattern": 1,
        "too little motion": 1,
    }
