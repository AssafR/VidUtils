"""Measure capture borders in decoded pixel coordinates."""

from dataclasses import dataclass
from collections.abc import Iterable

import numpy as np

from crop_edge_measurement import (
    EDGES, EdgeObservation, _black_lines, _edge_visibility, _gray, _measure,
    _observe_edge, _oriented, _usable_picture, measure_frame_edges,
)
from crop_previews import draw_crop_overlay, shade_crop
from crop_subtitles import _bottom_glyphs, _subtitle_limit, _tilt_subtitle_limit
from crop_video import analyze_crop_video, stratified_frame_indices as _sample_indices


@dataclass(frozen=True)
class EdgeAnalysis:
    active_picture_inset: int | None
    recommended_crop: int
    defect_types: tuple[str, ...]
    observed_range: tuple[int, int] | None
    subtitle_limit: int | None
    residual_distortion: int
    status: str
    field_depths: tuple[int, int] | None
    tilt_extent: int | None = None


@dataclass(frozen=True)
class CropAnalysis:
    width: int
    height: int
    edges: dict[str, EdgeAnalysis]
    frames_analyzed: int = 0
    sampled: bool = False

    @property
    def rectangle(self) -> tuple[int, int, int, int]:
        """Return the kept rectangle as (x0, y0, x1, y1), end exclusive."""
        left, right, top, bottom = (self.edges[k].recommended_crop for k in EDGES)
        return left, top, self.width - right, self.height - bottom


def _weighted_depth(depths, weights, quantile):
    order = np.argsort(depths)
    cumulative = np.cumsum(np.asarray(weights)[order])
    index = np.searchsorted(cumulative, cumulative[-1] * quantile, side="right")
    return int(np.asarray(depths)[order[index]])


def analyze_crop_frames(
    frames: Iterable[np.ndarray], *, subtitle_margin: int = 3,
    sample_every: int = 1,
) -> CropAnalysis:
    """Sample picture evidence at a fixed stride and check text on every frame.

    A re-readable video isn't required. Text limits are accumulated over the
    outer quarter while picture measurements use sampled frames. The input
    must contain every frame for a whole-video subtitle recommendation.
    """
    if subtitle_margin < 0 or sample_every < 1:
        raise ValueError("Expected a nonnegative margin and positive sample stride")
    measurements: dict[str, list[EdgeObservation]] = {name: [] for name in EDGES}
    subtitle_limits: dict[str, int | None] = dict.fromkeys(EDGES)
    glyph_frames = []
    shape = None
    for index, frame in enumerate(frames):
        gray = _gray(frame)
        if shape is not None and gray.shape != shape:
            raise ValueError("Frame dimensions changed")
        shape = gray.shape
        usable = _usable_picture(gray)
        for name, edge in _oriented(gray).items():
            if index % sample_every == 0 and usable:
                measurements[name].append(_observe_edge(edge, name))
            # Track the frame's own matte depth so intact picture farther
            # inward doesn't enter the text scan.
            trim = edge.shape[1] // 8
            strip = edge[:edge.shape[0] // 4, trim:edge.shape[1] - trim]
            dark = _black_lines(strip, name)
            matte = next((i for i, value in enumerate(dark) if not value), len(dark))
            if matte and (usable or matte < len(dark)):
                bound = _subtitle_limit(edge, matte, subtitle_margin, name)
                if bound is not None:
                    prior = subtitle_limits[name]
                    subtitle_limits[name] = bound if prior is None else min(prior, bound)
            if name == "bottom":
                glyph_frames.append(_bottom_glyphs(edge))
    if shape is None:
        raise ValueError("Expected at least one frame")
    edges = {}
    for name, observations in measurements.items():
        if not observations:
            edges[name] = EdgeAnalysis(None, 0, (), None, None, 0, "insufficient", None)
            continue
        depths = [row.inset for row in observations]
        # Require agreement from at least 80% of usable sampled frames.
        weights = [row.visibility_weight for row in observations]
        inset = _weighted_depth(depths, weights, .20)
        types = tuple(k for k in ("black_bar", "noise", "tilt")
                      if sum(k in row.defect_types for row in observations) * 5 >= len(depths) * 4)
        # A matte or dark scene can hide a shallow tracking band. Count
        # agreement among frames with a visible transition in the band search
        # range, and still require support across the overall sample.
        visible_band = [row for row in observations if row.inset <= 32]
        tilt_depths = [(row.inset, row.visibility_weight) for row in visible_band
                       if "tilt" in row.defect_types]
        tilt_extent = (_weighted_depth(*zip(*tilt_depths), .50)
                       if len(tilt_depths) * 2 > len(visible_band)
                       and len(tilt_depths) * 8 >= len(observations) else None)
        bound = subtitle_limits[name]
        if name == "bottom" and tilt_extent is not None and inset <= 32:
            top_depths = [row.inset for row in measurements["top"]]
            letterboxed = sum(depth >= 24 for depth in top_depths) * 2 > len(top_depths)
            if not letterboxed:
                bound = _tilt_subtitle_limit(glyph_frames, tilt_extent, subtitle_margin)
        subtitle = bound if bound is not None and bound < inset else None
        crop = min(inset, subtitle) if subtitle is not None else inset
        fields = None
        field_observations = [row for row in observations if row.field_depths is not None]
        if field_observations:
            fields = tuple(_weighted_depth([row.field_depths[p] for row in field_observations],
                                           [row.visibility_weight for row in field_observations], .20)
                           for p in (0, 1))
        edges[name] = EdgeAnalysis(
            inset, crop, types, (min(depths), max(depths)), subtitle,
            max(0, max(inset if "noise" in types else 0, tilt_extent or 0) - crop),
            "detected" if inset else ("intermittent" if max(depths) else "clean"), fields,
            tilt_extent,
        )
    return CropAnalysis(shape[1], shape[0], edges, index + 1)


def analyze_crop_frame(frame: np.ndarray, *, subtitle_margin: int = 3) -> CropAnalysis:
    return analyze_crop_frames([frame], subtitle_margin=subtitle_margin)
