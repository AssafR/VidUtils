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


def _horizontal_subtitle_candidates(edge, depth, name):
    if not depth:
        return []
    return horizontal_candidates_from_mask((edge[:depth] >= 65).astype(np.uint8), edge.shape[0], name)


def horizontal_candidates_from_mask(foreground, height, name):
    _, _, stats, _ = cv2.connectedComponentsWithStats(foreground)
    components = [tuple(map(int, (x, y, w, h))) for x, y, w, h, area in stats[1:]
                  if area >= 2 and h <= 48 and w <= max(6, 3 * h)]
    anchors = [(x, y, w, h) for x, y, w, h in components if h >= 5]
    candidates = []
    for x, y, w, h in components:
        same_line = [(ax, aw, ah) for ax, ay, aw, ah in anchors if abs(y - ay) <= 4]
        if not same_line:
            continue
        nearby = any(max(0, ax - x - w, x - ax - aw) <= max(6, ah)
                     for ax, aw, ah in same_line)
        tiny_isolated = w <= 4 and h <= 3 and w * h <= 8 and not nearby
        box = (x, y if name == "top" else height - y - h, w, h)
        candidates.append((y, box, tiny_isolated))
    return candidates


def _subtitle_limit(edge, depth, margin, name):
    """Protect local high-contrast foreground throughout the candidate strip."""
    if not depth:
        return None
    if name in ("left", "right"):
        return _side_subtitle_limit(edge, depth, margin)
    candidates = _horizontal_subtitle_candidates(edge, depth, name)
    return max(0, min(y for y, _, _ in candidates) - margin - 2) if candidates else None


def supports_shallow_matte_candidate(depth, box, isolated_tiny, inset, neighbors):
    """Require text-line evidence for a non-tiny shape barely touching a thin bar."""
    if 0 < inset <= depth:
        return False  # The crop would keep the entire component.
    if not 0 < inset <= 12:
        return True
    if isolated_tiny or depth < inset - 1:
        return True
    x, _, width, height = box
    return any(
        other != box and other[3] >= 5 and abs(depth - other_depth) <= 4
        and max(0, other[0] - x - width, x - other[0] - other[2]) <= max(12, 2 * height)
        and abs(other[3] - height) <= max(5, height // 2)
        for other_depth, other, _ in neighbors
    )
