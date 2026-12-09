import pytest

from interlacing_recommendation import recommend_interlacing
from pal_cadence_probe import measure_field_window, synthetic_frames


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
