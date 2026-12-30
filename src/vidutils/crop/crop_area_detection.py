"""Measure capture borders in decoded pixel coordinates."""

from dataclasses import dataclass
from collections.abc import Iterable
import zlib

import numpy as np

from vidutils.crop.crop_edge_measurement import (
    EDGES, EdgeObservation, _black_lines, _edge_visibility, _gray, _measure,
    _observe_edge, _oriented, _usable_picture, measure_frame_edges,
)
from vidutils.crop.crop_previews import draw_crop_overlay, shade_crop
from vidutils.crop.crop_layout import LetterboxEvidence, letterbox_outliers, visible_picture_start
from vidutils.crop.crop_subtitles import horizontal_candidates_from_mask, supports_shallow_matte_candidate, _subtitle_limit
from vidutils.crop.crop_video import SampledFrame, analyze_crop_video, stratified_frame_indices as _sample_indices
from vidutils.crop.logo_detection import LogoMark, build_logo_mask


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
    subtitle_frame: int | None = None
    subtitle_box: tuple[int, int, int, int] | None = None
    subtitle_cap_before_logos: int | None = None
    subtitle_cap_after_logos: int | None = None


@dataclass(frozen=True)
class CropAnalysis:
    width: int
    height: int
    edges: dict[str, EdgeAnalysis]
    frames_analyzed: int = 0
    sampled: bool = False
    letterbox: LetterboxEvidence | None = None
    sample_end_trim: float = 0
    ignored_logo_marks: int = 0
    ignored_transient_marks: int = 0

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


@dataclass
class CropEvidence:
    shape: tuple[int, int]
    measurements: dict[str, list[EdgeObservation]]
    subtitle_candidates: list[tuple[int, str, int, tuple[int, int, int, int] | None, bool]]
    layouts: list[tuple[int | None, int | None]]
    subtitle_margin: int
    frame_indices: list[int]
    horizontal_masks: dict[tuple[int, str], tuple[int, bytes]]
    matte_depths: list[tuple[int, int]] | None = None


class CropDetector:
    """Collect crop and text evidence from frames supplied by a caller."""

    def __init__(self, *, subtitle_margin: int = 3, sample_every: int = 1,
                 cache_logo_masks: bool = True):
        if subtitle_margin < 0 or sample_every < 1:
            raise ValueError("Expected a nonnegative margin and positive sample stride")
        self.subtitle_margin = subtitle_margin
        self.sample_every = sample_every
        self.measurements = {name: [] for name in EDGES}
        self.subtitle_candidates = []
        self.layouts = []
        self.frame_indices = []
        self.cache_logo_masks = cache_logo_masks
        self.horizontal_masks = {}
        self.matte_depths = []
        self.shape = None

    def observe(self, frame: SampledFrame) -> None:
        index = len(self.layouts)
        gray = frame.gray
        if self.shape is not None and gray.shape != self.shape:
            raise ValueError("Frame dimensions changed")
        self.shape = gray.shape
        usable = _usable_picture(gray)
        oriented = _oriented(gray)
        horizontal_depths = []
        for name, edge in oriented.items():
            observation = None
            if index % self.sample_every == 0 and usable:
                observation = _observe_edge(edge, name)
                self.measurements[name].append(observation)
            # Track the frame's own matte depth so intact picture farther
            # inward doesn't enter the text scan.
            trim = edge.shape[1] // 8
            strip = edge[:edge.shape[0] // 4, trim:edge.shape[1] - trim]
            dark = _black_lines(strip, name)
            matte = next((i for i, value in enumerate(dark) if not value), len(dark))
            if observation is not None:
                matte = max(matte, observation.flat_side_depth)
            if name in ("top", "bottom"):
                horizontal_depths.append(matte)
            if matte and (usable or matte < len(dark)):
                if name in ("top", "bottom"):
                    foreground = (edge[:matte] >= 65).astype(np.uint8)
                    for depth, box, tiny in horizontal_candidates_from_mask(foreground, gray.shape[0], name):
                        self.subtitle_candidates.append((index, name, depth, box, tiny))
                    if self.cache_logo_masks and foreground.any():
                        self.horizontal_masks[index, name] = (
                            matte, zlib.compress(np.packbits(foreground).tobytes(), level=1))
                else:
                    bound = _subtitle_limit(edge, matte, self.subtitle_margin, name)
                    if bound is not None:
                        self.subtitle_candidates.append((index, name, bound, None, False))
        # Layout evidence is also needed on unsampled frames: they can
        # contribute subtitle bounds in sequential scans.
        self.layouts.append(tuple(visible_picture_start(oriented[name]) for name in ("top", "bottom")))
        self.matte_depths.append(tuple(horizontal_depths))
        self.frame_indices.append(frame.index)

    def finish(self) -> CropEvidence:
        if self.shape is None:
            raise ValueError("Expected at least one frame")
        return CropEvidence(self.shape, self.measurements, self.subtitle_candidates,
                            self.layouts, self.subtitle_margin, self.frame_indices,
                            self.horizontal_masks, self.matte_depths)


def _recurring_wide_tilt(visible_band, total):
    """Confirm a detached transition using its depth across frames.

    Keep the first pass's majority and one-eighth support requirements.
    A wide search can match scene detail, so require at least three frames
    to agree on the boundary even when the sample is small.
    """
    depths = [row.wide_tilt_depth for row in visible_band if row.wide_tilt_depth is not None]
    required = max(3, len(visible_band) // 2 + 1, (total + 7) // 8)
    if len(depths) < required:
        return None
    center = np.median(depths)
    agreeing = [depth for depth in depths if abs(depth - center) <= 2]
    if len(agreeing) >= required:
        return int(np.median(agreeing))
    return None


def resolve_crop(evidence: CropEvidence, *, logos: Iterable[LogoMark] = (),
                 check_tiny_mark=None) -> CropAnalysis:
    """Apply clip-level layout, tilt, logo, and subtitle policy to observations."""
    shape, measurements, layouts = evidence.shape, evidence.measurements, evidence.layouts
    logos = tuple(logos)
    insets = {
        name: _weighted_depth([row.inset for row in rows],
                              [row.visibility_weight for row in rows], .20)
        for name, rows in measurements.items() if rows
    }
    excluded, letterbox = letterbox_outliers(layouts, insets.get("top", 0), insets.get("bottom", 0),
                                            matte_depths=evidence.matte_depths)
    subtitle_limits = {}
    unfiltered_limits: dict[str, int] = {}
    filtered_limits: dict[str, int] = {}
    ignored_logo_marks = 0
    matte_masks = {}
    for name in ("top", "bottom"):
        inset = insets.get(name, 0)
        marks = [mark for mark in logos if (
            mark.box[1] + mark.box[3] <= inset if name == "top"
            else mark.box[1] >= shape[0] - inset
        )]
        if marks:
            # The top matte can contain faint logo flourishes outside the
            # persistent footprint. Keep the tighter margin near subtitles below.
            mask = build_logo_mask(shape, marks, padding=10 if name == "top" else 2)
            # Clip the padded footprint at the measured matte boundary.
            oriented_mask = mask if name == "top" else mask[::-1]
            oriented_mask[inset:] = 0
            matte_masks[name] = oriented_mask
    recheck = {key for key in evidence.horizontal_masks if key[1] in matte_masks
               and key[0] not in excluded}

    uncertain = []

    def protect(index, name, bound, box, tiny=False):
        filtered_limits[name] = min(filtered_limits.get(name, bound), bound)
        if tiny and check_tiny_mark is not None:
            uncertain.append((bound, index, name, box))
            return
        prior = subtitle_limits.get(name)
        if prior is None or bound < prior[0]:
            subtitle_limits[name] = (bound, evidence.frame_indices[index], box)

    original_counts = {}
    horizontal_candidates = {}
    for index, name, depth, box, tiny in evidence.subtitle_candidates:
        if index not in excluded:
            bound = depth if box is None else max(0, depth - evidence.subtitle_margin - 2)
            key = index, name
            if box is not None:
                horizontal_candidates.setdefault(key, []).append((depth, box, tiny))
            if key in recheck:
                original_counts[key] = original_counts.get(key, 0) + 1
            elif box is None:
                protect(index, name, bound, box, tiny)
    for (index, name) in recheck:
        candidates = horizontal_candidates.get((index, name), ())
        for depth, box, tiny in candidates:
            if supports_shallow_matte_candidate(depth, box, tiny, insets.get(name, 0), candidates):
                bound = max(0, depth - evidence.subtitle_margin - 2)
                unfiltered_limits[name] = min(unfiltered_limits.get(name, bound), bound)
    for index, name in sorted(recheck):
        depth, packed = evidence.horizontal_masks[index, name]
        data = np.frombuffer(zlib.decompress(packed), dtype=np.uint8)
        foreground = np.unpackbits(data, count=depth * shape[1]).reshape(depth, shape[1])
        excluded_pixels = matte_masks[name][:depth] != 0
        foreground[excluded_pixels] = 0
        candidates = horizontal_candidates_from_mask(foreground, shape[0], name)
        ignored_logo_marks += max(0, original_counts.get((index, name), 0) - len(candidates))
        horizontal_candidates[index, name] = candidates
    for (index, name), candidates in horizontal_candidates.items():
        for depth, box, tiny in candidates:
            if supports_shallow_matte_candidate(depth, box, tiny, insets.get(name, 0), candidates):
                bound = max(0, depth - evidence.subtitle_margin - 2)
                if (index, name) not in recheck:
                    unfiltered_limits[name] = min(unfiltered_limits.get(name, bound), bound)
                protect(index, name, bound, box, tiny)
    ignored_transient_marks = 0
    for bound, index, name, box in sorted(uncertain):
        inset = insets.get(name, 0)
        if bound >= min(inset, subtitle_limits.get(name, (inset, None, None))[0]):
            continue
        if check_tiny_mark(evidence.frame_indices[index], box) is False:
            ignored_transient_marks += 1
        else:
            protect(index, name, bound, box)
    edges = {}
    for name, observations in measurements.items():
        if not observations:
            edges[name] = EdgeAnalysis(None, 0, (), None, None, 0, "insufficient", None)
            continue
        depths = [row.inset for row in observations]
        # Require agreement from at least 80% of usable sampled frames.
        weights = [row.visibility_weight for row in observations]
        inset = insets[name]
        types = tuple(k for k in ("black_bar", "noise", "tilt")
                      if sum(k in row.defect_types for row in observations) * 5 >= len(depths) * 4)
        if name in ("left", "right"):
            candidates = np.array([row.flat_side_depth for row in observations])
            supported = candidates[candidates > inset]
            if supported.size >= 5:
                center = int(np.median(supported))
                agreeing = supported[np.abs(supported - center) <= 3]
                if agreeing.size * 5 < len(depths) * 3:
                    # A soft or noisy transition can move the measured
                    # boundary by a few columns. Pool only nearby depths.
                    ordered = np.sort(supported)
                    ends = np.searchsorted(ordered, ordered + 12, side="right")
                    start = int(np.argmax(ends - np.arange(ordered.size)))
                    agreeing = ordered[start:ends[start]]
                if agreeing.size >= 5 and agreeing.size * 5 >= len(depths) * 3:
                    inset = int(np.min(agreeing))
                    depths += agreeing.tolist()
                    if "black_bar" not in types:
                        types = ("black_bar", *types)
        # A matte or dark scene can hide a shallow tracking band. Count
        # agreement among frames with a visible transition in the band search
        # range, and still require support across the overall sample.
        visible_band = [row for row in observations if row.inset <= 32]
        tilt_depths = [(row.inset, row.visibility_weight) for row in visible_band
                       if "tilt" in row.defect_types]
        tilt_extent = (_weighted_depth(*zip(*tilt_depths), .50)
                       if len(tilt_depths) * 2 > len(visible_band)
                       and len(tilt_depths) * 8 >= len(observations) else None)
        if name == "bottom" and tilt_extent is None:
            tilt_extent = _recurring_wide_tilt(visible_band, len(observations))
        # Tilt depth is measured from the original edge and already includes
        # any outer border. Cover it without counting the border twice.
        target = max(inset, tilt_extent or 0)
        # Confirmed recurring tilt takes precedence over subtitle candidates
        # on this edge. Subtitle checks still constrain edges with no tilt.
        bound, frame, box = subtitle_limits.get(name, (None, None, None))
        if tilt_extent is not None:
            bound = None
        subtitle = bound if bound is not None and bound < target else None
        previous = unfiltered_limits.get(name)
        after_logos = filtered_limits.get(name, target)
        logo_cap = (previous if tilt_extent is None and previous is not None
                    and previous < min(target, after_logos) else None)
        crop = min(target, subtitle) if subtitle is not None else target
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
            subtitle_frame=frame if subtitle is not None else None,
            subtitle_box=box if subtitle is not None else None,
            subtitle_cap_before_logos=logo_cap,
            subtitle_cap_after_logos=after_logos if logo_cap is not None and after_logos < target else None,
        )
    return CropAnalysis(shape[1], shape[0], edges, len(layouts), letterbox=letterbox,
                        ignored_logo_marks=ignored_logo_marks,
                        ignored_transient_marks=ignored_transient_marks)


def analyze_crop_frames(
    frames: Iterable[np.ndarray], *, subtitle_margin: int = 3, sample_every: int = 1,
) -> CropAnalysis:
    """Analyze decoded frames without requiring a video reader."""
    detector = CropDetector(subtitle_margin=subtitle_margin, sample_every=sample_every,
                            cache_logo_masks=False)
    for index, frame in enumerate(frames):
        detector.observe(SampledFrame(index, frame))
    return resolve_crop(detector.finish())


def analyze_crop_frame(frame: np.ndarray, *, subtitle_margin: int = 3) -> CropAnalysis:
    return analyze_crop_frames([frame], subtitle_margin=subtitle_margin)
