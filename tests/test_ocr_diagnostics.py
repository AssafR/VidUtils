import numpy as np

from ocr_diagnostics import compare_ocr


def test_ocr_comparison_changes_only_disconnected_specks_and_detection():
    original = np.full((16, 32, 3), 255, dtype=np.uint8)
    original[4:12, 8:20] = 0
    original[8, 20] = 0  # Touches the letter and must survive.
    original[2, 25] = 0
    seen = []

    def detect(image):
        seen.append(("detect", image.copy()))
        return []

    def recognize(image):
        seen.append(("recognize", image.copy()))
        return []

    trials = compare_ocr(original, detect, recognize)
    assert [kind for kind, _ in seen] == ["detect", "recognize", "detect", "recognize"]
    assert [trial.pixels_removed for trial in trials] == [0, 0, 1, 1]
    expected = original.copy()
    expected[2, 25] = 255
    for (_, image), want in zip(seen, (original, original, expected, expected), strict=True):
        np.testing.assert_array_equal(image, want)
    assert original[2, 25, 0] == 0
