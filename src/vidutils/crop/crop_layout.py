"""Identify clear horizontal layout changes before applying subtitle caps."""

from dataclasses import dataclass

import numpy as np

DEFAULT_LAYOUT_AGREEMENT_PERCENT = 80


@dataclass(frozen=True)
class LetterboxEvidence:
    matching: int
    outlying: int
    excluded: int


def visible_picture_start(edge: np.ndarray) -> int | None:
    """Find sustained bright picture spanning multiple parts of an edge."""
    rows, columns = edge.shape
    strip = edge[:rows // 4 + 16, columns // 8:columns - columns // 8]
    if len(strip) < 16 or strip.shape[1] < 6:
        return None
    sections = np.stack([(section >= 50).mean(axis=1) >= .25
                         for section in np.array_split(strip, 6, axis=1)])
    broad = sections.sum(axis=0) >= 3
    starts = np.flatnonzero(np.convolve(broad.astype(int), np.ones(16, dtype=int), "valid") >= 12)
    return int(starts[0]) if starts.size else None


def letterbox_outliers(layouts, top_inset, bottom_inset, *, matte_depths=None):
    """Exclude clear contradictions only with strong recurring layout evidence."""
    if min(top_inset, bottom_inset) < 24:
        return set(), None
    matching = 0
    outlying = set()
    for index, (top, bottom) in enumerate(layouts):
        edges = ((top, top_inset), (bottom, bottom_inset))
        if matte_depths is not None:
            matte_edges = tuple(zip(matte_depths[index], (top_inset, bottom_inset)))
            # Subtitle lines can light up the broad-picture probe inside a
            # matte. Require a much shallower measured matte to contradict it.
            if any(depth < expected - min(32, expected // 2) for depth, expected in matte_edges):
                outlying.add(index)
            elif (top is not None or bottom is not None) and all(
                abs(depth - expected) <= 12 for depth, expected in matte_edges
            ):
                matching += 1
        elif any(start is not None and start < expected - 16 for start, expected in edges):
            outlying.add(index)
        elif all(start is not None and abs(start - expected) <= 12 for start, expected in edges):
            matching += 1
    confident = matching + len(outlying)
    excluded = (outlying if confident >= 10
                and matching * 100 >= confident * DEFAULT_LAYOUT_AGREEMENT_PERCENT else set())
    return excluded, LetterboxEvidence(matching, len(outlying), len(excluded))
