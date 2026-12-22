"""Render crop diagnostics on a copy of the original frame."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from vidutils.crop.crop_area_detection import CropAnalysis


def draw_crop_overlay(frame: np.ndarray, result: CropAnalysis) -> np.ndarray:
    """Draw picture boundaries in orange and the recommended crop in green."""
    overlay = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame.copy()
    left, right, top, bottom = (result.edges[k].active_picture_inset or 0 for k in ("left", "right", "top", "bottom"))
    cv2.rectangle(overlay, (left, top), (result.width - right - 1, result.height - bottom - 1),
                  (0, 140, 255), 1)
    x0, y0, x1, y1 = result.rectangle
    cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 0), 1)
    return overlay


def shade_crop(frame: np.ndarray, result: CropAnalysis) -> np.ndarray:
    """Shade removed pixels yellow and leave the kept pixels unchanged."""
    if frame.shape[:2] != (result.height, result.width):
        raise ValueError("Frame dimensions differ from the crop analysis")
    preview = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame.copy()
    x0, y0, x1, y1 = result.rectangle
    removed = np.ones(frame.shape[:2], dtype=bool)
    removed[y0:y1, x0:x1] = False
    preview[removed] = np.rint(preview[removed] * .45 + np.array([0, 255, 255]) * .55)
    return preview
