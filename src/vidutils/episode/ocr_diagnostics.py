"""Controlled OCR comparisons on a dark-on-light composite crop."""

from dataclasses import dataclass

import cv2
import numpy as np

from vidutils.episode.episode_title_finder import Engine, TextLine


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


def bright_text_line_focus_crop(image):
    """Focus recognition on the strongest horizontal bright-stroke band.

    Intended for a region containing one short title plus unrelated persistent
    edges. Measure foreground density away from the outer frame borders, then
    crop the strongest row band with padding. No specific title position is assumed.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    if height < 12 or width < 12:
        return bright_single_line_crop(image)
    margin = max(1, round(width * .05))
    foreground = (gray > 140).astype(np.uint8)
    middle = foreground[:, margin:width-margin]
    band_height = min(height, max(12, round(height * .18)))
    row_density = middle.sum(axis=1)
    scores = np.convolve(row_density, np.ones(band_height), mode="valid")
    if len(scores) == 0 or scores.max() < 25:
        return None
    top = int(scores.argmax())
    band = middle[top:top+band_height]
    active_columns = np.flatnonzero(band.any(axis=0))
    if not len(active_columns):
        return None
    # Keep the dominant horizontal group, separated from distant picture edges.
    groups = np.split(active_columns, np.flatnonzero(np.diff(active_columns) > max(8, round(width * .04))) + 1)
    strongest = max(groups, key=lambda group: band[:, group[0]:group[-1]+1].sum())
    group_left, group_right = int(strongest[0]), int(strongest[-1]) + 1
    group = band[:, group_left:group_right]
    density = group.sum(axis=1)
    active_rows = np.flatnonzero(density >= max(2, density.max() * .2))
    if not len(active_rows):
        return None
    row_start, row_end = int(active_rows[0]), int(active_rows[-1]) + 1
    x, y, w, h = cv2.boundingRect(group[row_start:row_end])
    x += group_left
    y += row_start
    if not w or not h:
        return None
    pad_x, pad_y = max(5, round(width * .024)), max(5, round(height * .06))
    left = max(0, x + margin - pad_x)
    right = min(width, x + margin + w + pad_x)
    bottom = min(height, top + y + h + pad_y)
    top = max(0, top + y - pad_y)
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
