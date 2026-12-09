"""Subtitle evidence for dark mattes."""

import cv2
import numpy as np


def _side_subtitle_limit(edge, depth, margin):
    # In the oriented view, x is the source row and y is the
    # inward distance from the left or right edge.
    roi = np.ascontiguousarray(edge[:depth + 96])
    _, _, stats, _ = cv2.connectedComponentsWithStats((roi >= 100).astype(np.uint8))
    glyphs = [(int(x), int(y), int(w), int(h)) for x, y, w, h, area in stats[1:]
              if 6 <= w <= 42 and 2 <= h <= 2 * w and area >= 8
              and roi.shape[1] * 2 // 3 <= x and x + w <= roi.shape[1] - 16]
    supported = []
    for x, y, w, h in glyphs:
        if y >= depth:
            continue
        neighbors = sum(
            abs((x + w) - (xx + ww)) <= 4
            and h <= yy - y <= h + 80
            and abs(ww - w) <= max(5, w // 2)
            for xx, yy, ww, _ in glyphs
        )
        if neighbors >= 2:
            supported.append((x, y, w))
    # A detached punctuation mark can sit farther out than the first glyph.
    bounds = [y for _, y, _ in supported]
    for x, y, w, h, area in stats[1:]:
        if area >= 2 and w <= 9 and h <= 9 and any(
            0 <= yy - y <= 12 and abs((x + w) - (xx + ww)) <= 4
            for xx, yy, ww in supported
        ):
            bounds.append(int(y))
    return max(0, min(bounds) - margin - 2) if bounds else None


def _subtitle_limit(edge, depth, margin, name):
    """Protect local high-contrast foreground throughout the candidate strip."""
    if not depth:
        return None
    if name in ("left", "right"):
        return _side_subtitle_limit(edge, depth, margin)
    roi = np.ascontiguousarray(edge[:depth])
    foreground = (roi >= 65).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(foreground)
    # Retain small marks as well as glyph bodies. A wide tear on its own
    # doesn't qualify as text, but ambiguous local foreground is protected.
    components = []
    for x, y, w, h, area in stats[1:count]:
        if area < 2 or h > 48 or w > max(6, 3 * h):
            continue
        components.append((int(y), h))
    anchors = [y for y, h in components if h >= 5]
    candidates = [y for y, _ in components if any(abs(y - anchor) <= 4 for anchor in anchors)]
    return max(0, min(candidates) - margin - 2) if candidates else None
