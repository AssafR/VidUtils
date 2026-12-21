"""Controlled OCR comparisons on a dark-on-light composite crop."""

from dataclasses import dataclass

import cv2
import numpy as np

from episode_title_finder import Engine, TextLine


@dataclass(frozen=True)
class OcrTrial:
    image_variant: str
    ocr_mode: str
    pixels_removed: int
    lines: tuple[TextLine, ...]


def bright_single_line_crop(image):
    """Return the tightly cropped bright line and its bounds in the input image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    x, y, w, h = cv2.boundingRect((gray > 140).astype(np.uint8))
    if not w or not h:
        return None
    left, top = max(0, x - 5), max(0, y - 5)
    right, bottom = min(image.shape[1], x + w + 5), min(image.shape[0], y + h + 5)
    return np.ascontiguousarray(image[top:bottom, left:right]), (left, top, right, bottom)


def bright_single_line(recognize: Engine) -> Engine:
    """Tightly crop bright letters on black and recognize one line without text detection."""
    def read(image):
        prepared = bright_single_line_crop(image)
        if prepared is None:
            return
        crop, (left, top, _, _) = prepared
        for line in recognize(crop):
            x0, y0, x1, y1 = line.box
            yield TextLine(line.text, (left + x0, top + y0, left + x1, top + y1), line.confidence)
    return read


def remove_specks(image: np.ndarray, *, max_area: int = 4, foreground_threshold: int = 245):
    """Whiten only small, disconnected non-white components."""
    if max_area < 0 or not 1 <= foreground_threshold <= 255:
        raise ValueError("Expected a nonnegative area and threshold in [1, 255]")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (gray < foreground_threshold).astype(np.uint8), connectivity=8
    )
    small = stats[:, cv2.CC_STAT_AREA] <= max_area
    small[0] = False
    specks = small[labels]
    result = image.copy()
    result[specks] = 255
    return result, int(specks.sum())


def compare_ocr(image: np.ndarray, detect_and_read: Engine, read_crop: Engine,
                *, max_speck_area: int = 4) -> tuple[OcrTrial, ...]:
    """Compare the same crop before and after cleanup, with and without detection."""
    cleaned, removed = remove_specks(image, max_area=max_speck_area)
    return tuple(
        OcrTrial(variant, mode, count, tuple(engine(crop)))
        for variant, crop, count in (("original", image, 0), ("despeckled", cleaned, removed))
        for mode, engine in (("detect_and_read", detect_and_read), ("recognition_only", read_crop))
    )
