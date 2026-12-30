"""Measure independent edge evidence in one decoded frame."""

from dataclasses import dataclass

import cv2
import numpy as np


EDGES = ("left", "right", "top", "bottom")


@dataclass(frozen=True)
class EdgeObservation:
    """Candidate edge depth and supporting evidence in source pixels."""

    inset: int
    defect_types: tuple[str, ...]
    visibility_weight: float
    field_depths: tuple[int, int] | None = None
    flat_side_depth: int = 0
    wide_tilt_depth: int | None = None


def _oriented(gray):
    return dict(zip(EDGES, (gray.T, gray.T[::-1], gray, gray[::-1])))


def _disturbed_lines(tile, bottom):
    """Compare edge-line statistics with those of the nearby interior."""
    data = tile.astype(np.float32)
    gradient = np.diff(data, axis=1)
    roughness = np.median(abs(gradient), axis=1)
    baseline = np.median(roughness[len(tile) // 2:])
    noisy = roughness > max(9, 3 * baseline + 3)
    shifted = np.zeros(len(tile), dtype=bool)
    if bottom and gradient.shape[1] > 40 and len(tile) > 4:
        # Same-parity row pairs in original coordinates. Score each horizontal
        # section independently to avoid following a single diagonal object.
        radius = 12
        votes = np.zeros(len(tile) - 2, dtype=int)
        for section in np.array_split(gradient, 4, axis=1):
            if section.shape[1] <= 2 * radius + 4:
                continue
            ref = section[2:, radius:-radius]
            costs = np.stack([
                np.mean(abs(section[:-2, radius + dx:section.shape[1] - radius + dx] - ref), axis=1)
                for dx in range(-radius, radius + 1)
            ])
            best = costs.argmin(axis=0)
            gain = costs[radius] - costs.min(axis=0)
            votes += (abs(best - radius) >= 2) & (gain > np.maximum(1.5, costs[radius] * .24))
        shifted[:-2] = votes >= 2
        differences = np.stack([
            np.mean(abs(section[:-2] - section[2:]), axis=1)
            for section in np.array_split(data, 4, axis=1)
        ])
        normal = np.median(differences[:, len(tile) // 2:], axis=1, keepdims=True)
        shifted[:-2] |= (differences > np.maximum(12, normal * 2.6 + 3)).sum(axis=0) >= 2
    return noisy, shifted


def _wide_tilt_depth(edge):
    """Find a displaced band separated from the black strip by quiet rows.

    On Leigh 01 the first clean rows hid a larger shift 13 rows from the
    bottom. See "Bottom tilt above a black border" in docs/crop-area-detection.md.
    """
    trim = edge.shape[1] // 8
    # Include two reference rows beyond the deepest allowed boundary.
    tile = edge[:34, trim:edge.shape[1] - trim]
    width = tile.shape[1]
    radius = min(128, width // 4)
    if radius <= 12:
        return None
    picture = np.flatnonzero(~_black_lines(tile, "bottom"))
    if not picture.size or picture[0] == 0:
        return None
    # Match two rows together so each field is compared with its own next
    # scanline. Leave room on both sides of each template for the full search.
    search = np.ascontiguousarray(tile, dtype=np.float32)
    best_gain = .08
    depth = None
    for i in range(picture[0], len(tile) - 3):
        scores = []
        for left, right in ((radius, width // 2), (width // 2, width - radius)):
            outer = search[i:i + 2, left - radius:right + radius]
            inner = search[i + 2:i + 4, left:right]
            if inner.std() < 3:
                break
            scores.append(cv2.matchTemplate(outer, inner, cv2.TM_CCOEFF_NORMED)[0])
        if len(scores) != 2:
            continue
        score = (scores[0] + scores[1]) / 2
        peak = int(score.argmax())
        gain = score[peak] - score[radius]
        # Both halves must improve at the same offset relative to zero shift.
        if (abs(peak - radius) > 12 and score[peak] > .55 and gain > best_gain
                and all(section[peak] - section[radius] > .025 for section in scores)):
            best_gain = gain
            depth = i + 2
    return depth


def _black_lines(tile, name):
    dark = tile <= 22
    fraction = dark.mean(axis=1)
    if name == "bottom":
        flank = max(1, tile.shape[1] // 6)
        # A long subtitle can occupy the middle of an otherwise dark matte.
        flanks_dark = (dark[:, :flank].mean(axis=1) >= .60
                       ) & (dark[:, -flank:].mean(axis=1) >= .60)
        return (fraction >= .64) | (flanks_dark & (fraction >= .40))
    if name == "top":
        return fraction >= .64
    black = fraction >= .50
    # Analog blur can leave one mixed column between a dark border and
    # bright picture. Include it when the luminance step continues inward.
    median = np.median(tile, axis=1)
    black[1:-1] |= (black[:-2] & (median[:-2] <= 12)
                     & (median[1:-1] <= 42) & (median[2:] - median[1:-1] >= 20))
    return black


def _edge_visibility(edge, inset):
    """Give well-exposed picture up to 25% more weight."""
    end = min(len(edge), max(1, inset) + 18)
    start = min(inset, end - 1)
    trim = edge.shape[1] // 8
    nearby = edge[start:end, trim:edge.shape[1] - trim]
    return 1.0 + .25 * float(np.clip(np.percentile(nearby, 75) / 128, 0, 1))


def _measure(edge, name):
    span = edge.shape[1]
    trim = span // 8
    limit = max(1, edge.shape[0] // 4)
    tile = edge[:limit, trim:span - trim]
    black = _black_lines(tile, name)
    # Disturbance is expected close to the edge. The wider scan permits mattes.
    depth = min(limit, 32)
    noisy, shifted = _disturbed_lines(tile[:depth], name == "bottom")
    labels = np.full(limit, "", dtype="<U16")
    labels[black] = "black_bar"
    labels[:depth][shifted & ~black[:depth]] = "tilt"
    labels[:depth][noisy & ~black[:depth]] = "noise"
    if name == "bottom":
        # Compare each parity independently and bridge an isolated weak row
        # between evidenced defect rows of that parity.
        field_depths = []
        for parity in (0, 1):
            lines = labels[parity::2]
            for i in range(1, len(lines) - 1):
                if not lines[i] and lines[i - 1] and lines[i + 1]:
                    lines[i] = lines[i + 1]
            first_clean = next((i for i, label in enumerate(lines) if not label), len(lines))
            field_depths.append(2 * (first_clean - 1) + parity + 1 if first_clean else 0)
        inset = max(field_depths)
        # Parities in original row order, rather than distance from the edge.
        if edge.shape[0] % 2 == 0:
            field_depths.reverse()
    else:
        inset = next((i for i, label in enumerate(labels) if not label), limit)
        field_depths = None
    types = tuple(dict.fromkeys(k for k in labels[:inset].tolist() if k))
    return inset, types, tuple(field_depths) if field_depths else None


def _gray(frame):
    if frame.dtype != np.uint8 or frame.ndim not in (2, 3) or min(frame.shape[:2]) < 8:
        raise ValueError("Expected a uint8 grayscale or BGR image at least 8 × 8")
    if frame.ndim == 3:
        if frame.shape[2] != 3:
            raise ValueError("Expected three BGR channels")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame


def _usable_picture(gray: np.ndarray) -> bool:
    height, width = gray.shape
    interior = gray[height // 4:3 * height // 4, width // 4:3 * width // 4]
    return bool(np.mean(interior > 28) >= .20
                and np.median(cv2.absdiff(interior[:, 1:], interior[:, :-1])) <= 35)


def _flat_side_depth(edge):
    limit, trim = edge.shape[0] // 4, edge.shape[1] // 8
    if limit < 5:
        return 0
    low, median, high = np.percentile(edge[:limit, trim:edge.shape[1] - trim], (10, 50, 90), axis=1)
    picture = (median > 35) | (high - low > 12)
    starts = np.flatnonzero(np.convolve(picture, np.ones(5, dtype=int), "valid") >= 4)
    if not starts.size:
        return 0
    depth = int(starts[0])
    if np.count_nonzero((median[:depth] > 22) & ~picture[:depth]) < 3:
        return 0
    # Avoid including isolated picture columns before the sustained boundary.
    early = np.flatnonzero(picture[:depth])
    return int(early[0]) if early.size else depth


def _observe_edge(edge: np.ndarray, name: str) -> EdgeObservation:
    depth, kinds, fields = _measure(edge, name)
    flat_depth = _flat_side_depth(edge) if name in ("left", "right") else 0
    wide_depth = None
    if name == "bottom" and depth <= 32 and "black_bar" in kinds:
        wide_depth = _wide_tilt_depth(edge)
    return EdgeObservation(depth, kinds, _edge_visibility(edge, depth), fields, flat_depth, wide_depth)


def measure_frame_edges(frame: np.ndarray) -> dict[str, EdgeObservation]:
    """Measure a decoded frame, or return an empty mapping for unusable picture."""
    gray = _gray(frame)
    if not _usable_picture(gray):
        return {}
    return {name: _observe_edge(edge, name) for name, edge in _oriented(gray).items()}
