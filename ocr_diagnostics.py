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
