import numpy as np

from vidutils.episode.ocr_diagnostics import bright_single_line, compare_ocr
from vidutils.episode.episode_title_finder import TextLine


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


def test_bright_single_line_crops_and_restores_box():
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    image[20:26, 25:75] = 255

    def recognize(crop):
        assert crop.shape == (16, 60, 3)
        assert crop[5:11, 5:55].min() == 255
        yield TextLine("title", (0, 0, 60, 16), .9)

    read = bright_single_line(recognize)
    assert list(read(image)) == [TextLine("title", (20, 15, 80, 31), .9)]
    assert list(read(np.zeros_like(image))) == []
def test_bright_text_line_focus_excludes_distant_artifacts():
    import cv2
    import numpy as np
    from vidutils.episode.ocr_diagnostics import bright_text_line_focus_crop

    image = np.zeros((120, 240, 3), dtype=np.uint8)
    cv2.rectangle(image, (3, 5), (8, 110), (255, 255, 255), -1)
    cv2.putText(image, "TITLE", (75, 65), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,) * 3, 2)
    crop, bounds = bright_text_line_focus_crop(image)
    assert bounds[0] > 30 and bounds[1] > 20 and bounds[3] < 105
    assert crop.max() == 255
