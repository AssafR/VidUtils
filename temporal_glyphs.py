"""Classical CV for bright strokes that persist across a short frame sequence."""

import cv2
import numpy as np


def glyph_response(gray):
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    contrast = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    return np.where(gray >= 135, contrast, 0).astype(np.uint8)


def composite_gray_frames(frames, *, min_fraction=.7):
    """Render persistent bright strokes as dark text on white."""
    if not 0 < min_fraction <= 1 or len(frames) < 2:
        raise ValueError("Expected at least two frames and a persistence fraction in (0, 1]")
    strokes = np.stack([glyph_response(gray) >= 35 for gray in frames])
    seeds = (np.mean(strokes, axis=0) >= min_fraction).astype(np.uint8)
    # Restore bright interiors of thick letters near persistent stroke edges.
    luma = np.stack(frames)
    bright = np.mean(luma >= 165, axis=0) >= min_fraction
    persistent = (seeds > 0) | ((cv2.dilate(seeds, np.ones((5, 5), np.uint8)) > 0) & bright)
    tone = np.clip(255 - (np.median(luma, axis=0) - 135) * 2.5, 0, 255)
    output = np.where(persistent, tone, 255).astype(np.uint8)
    return cv2.cvtColor(output, cv2.COLOR_GRAY2BGR)
