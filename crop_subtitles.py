"""Subtitle evidence for dark mattes and shallow tracking bands."""

import cv2
import numpy as np


def _subtitle_limit(edge, depth, margin, name):
    """Protect local high-contrast foreground throughout the candidate strip."""
    if not depth:
        return None
    roi = np.ascontiguousarray(edge[:depth])
    foreground = (roi >= 65).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(foreground)
    # Retain small marks as well as glyph bodies. A wide tear on its own
    # doesn't qualify as text, but ambiguous local foreground is protected.
    side = name in ("left", "right")
    components = []
    for x, y, w, h, area in stats[1:count]:
        if area < 2 or h > 48 or w > max(6, 3 * h):
            continue
        # Side mattes often contain picture bleed at the inner boundary and
        # capture artifacts at the corners.
        if side and (2 * w < h or y + h == depth
                     or x < 16 or x + w > roi.shape[1] - 16):
            continue
        components.append((int(y), h))
    anchors = [y for y, h in components if h >= 5]
    candidates = [y for y, _ in components if any(abs(y - anchor) <= 4 for anchor in anchors)]
    return max(0, min(candidates) - margin - 2) if candidates else None


def _bottom_glyphs(edge):
    """Collect bright glyph-like components with picture context above the band."""
    region = (edge[:min(88, len(edge))] >= 100).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(region)
    return [(int(x), int(y), int(w), int(h)) for x, y, w, h, area in stats[1:]
            if area >= 2 and w <= 45 and h <= 40]


def _tilt_subtitle_limit(glyph_frames, depth, margin):
    # A normal subtitle line supplies a baseline across several glyphs.
    # Learn the usual baseline from clear lines higher in the picture.
    usual = []
    for glyphs in glyph_frames:
        anchors = [(x, y) for x, y, w, h in glyphs if h >= 9 and w <= 2 * h]
        usual.extend(y for x, y in anchors if y >= depth + 8 and
                     sum(abs(y - yy) <= 4 and 0 < abs(x - xx) <= 100
                         for xx, yy in anchors) >= 2)
    baseline = float(np.median(usual)) if usual else None
    limits = []
    for glyphs in glyph_frames:
        anchors = [(x, y, w, h) for x, y, w, h in glyphs
                   if h >= 9 and w <= 2 * h and y + h >= depth + 4]
        for x, y, w, h in glyphs:
            if y >= depth + margin:
                continue
            joins_picture = (y < depth and h >= 9 and w <= h and y + h >= depth + 4)
            neighbors = sum(yy < depth and abs(y - yy) <= 4 and 0 < abs(x - xx) <= 80
                            for xx, yy, _, _ in anchors)
            on_usual_line = baseline is not None and abs(y - baseline) <= 5
            if joins_picture or neighbors >= 2 or (neighbors and on_usual_line):
                limits.append(max(0, y - margin - 2))
    return min(limits, default=None)
