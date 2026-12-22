"""Detect persistent bright corner overlays without opening a video."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class LogoMark:
    box: tuple[int, int, int, int]  # x, y, width, height
    support: int
    samples: int
    footprint: bytes  # row-major 0/1 pixels local to box


class LogoDetector:
    """Collect stable corner components across changing pictures."""

    def __init__(self, *, sample_every=1, picture_bounds=None):
        if sample_every < 1:
            raise ValueError("Expected a positive logo sample stride")
        self.sample_every = sample_every
        self.picture_bounds = picture_bounds
        self.seen = 0
        self.samples = 0
        self.tracks = {}
        self.bright_counts = {}
        self.first_index = self.last_index = None

    def observe(self, frame):
        self.seen += 1
        if (self.seen - 1) % self.sample_every:
            return
        gray, index = frame.gray, frame.index
        height, width = gray.shape
        cw, ch = width // 4, height // 5
        if not cw or not ch:
            return
        self.samples += 1
        if self.first_index is None:
            self.first_index = index
        self.last_index = index
        scene = cv2.resize(gray[ch:height - ch, cw:width - cw], (8, 8),
                           interpolation=cv2.INTER_AREA).astype(np.float32)
        regions = {(ox, oy, cw, ch) for oy in (0, height - ch) for ox in (0, width - cw)}
        if self.picture_bounds is not None:
            x0, y0, x1, y1 = self.picture_bounds
            if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                raise ValueError("Picture bounds must be inside the decoded frame")
            pw, ph = (x1 - x0) // 4, (y1 - y0) // 5
            if pw and ph:
                regions.update((ox, oy, pw, ph) for oy in (y0, y1 - ph) for ox in (x0, x1 - pw))
        seen = set()
        for ox, oy, region_width, region_height in sorted(regions):
            region = gray[oy:oy + region_height, ox:ox + region_width]
            key = (ox, oy, region_width, region_height)
            if key not in self.bright_counts:
                self.bright_counts[key] = np.zeros(region.shape, dtype=np.int32)
            # Count faint pixels for footprint recovery. The component
            # detector below still requires brighter evidence for anchors.
            self.bright_counts[key] += region >= 40
            for threshold in (65, 160):
                self._observe_region(region, ox, oy, threshold, index, scene, seen)

    def _observe_region(self, region, ox, oy, threshold, index, scene, seen):
        region_height, region_width = region.shape
        mask = cv2.inRange(region, threshold, 255)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
            if area < 4 or w > region_width // 2 or h > max(5, region_height // 3):
                continue
            component = (labels[y:y + h, x:x + w] == label).astype(np.uint8)
            shape = cv2.resize(component, (5, 5), interpolation=cv2.INTER_NEAREST)
            box = tuple(map(int, (ox + x, oy + y, w, h)))
            key = (box, shape.tobytes())
            if key in seen:
                continue
            seen.add(key)
            track = self.tracks.get(key)
            if track is None:
                self.tracks[key] = [1, index, index, scene, False, component.tobytes()]
            else:
                track[0] += 1
                track[2] = index
                if not track[4]:
                    track[4] = np.mean(abs(scene - track[3])) >= 10

    def finish(self) -> tuple[LogoMark, ...]:
        if self.samples < 6 or self.first_index == self.last_index:
            return ()
        span = self.last_index - self.first_index
        marks = tuple(LogoMark(box, count, self.samples, footprint)
                     for (box, _), (count, first, last, _, varied, footprint) in self.tracks.items()
                     if count >= 6 and count * 5 >= self.samples * 4
                     and (last - first) * 2 >= span and varied)
        # A glyph can stay in place while compression changes its component
        # outline. Recover persistent pixels near independently confirmed marks.
        extra = []
        for (ox, oy, width, height), counts in self.bright_counts.items():
            stable = counts * 5 >= self.samples * 4
            if np.count_nonzero(stable) > stable.size // 2:
                continue
            anchors = np.zeros(counts.shape, dtype=np.uint8)
            for mark in marks:
                x, y, w, h = mark.box
                if ox <= x and x + w <= ox + width and oy <= y and y + h <= oy + height:
                    footprint = np.frombuffer(mark.footprint, dtype=np.uint8).reshape(h, w)
                    area = anchors[y - oy:y - oy + h, x - ox:x - ox + w]
                    np.maximum(area, footprint, out=area)
            if not anchors.any():
                continue
            nearby = cv2.dilate(anchors, np.ones((17, 81), dtype=np.uint8))
            persistent = (stable & (nearby != 0) & (anchors == 0)).astype(np.uint8)
            _, labels, stats, _ = cv2.connectedComponentsWithStats(persistent)
            for label, (x, y, w, h, _) in enumerate(stats[1:], 1):
                patch = labels[y:y + h, x:x + w] == label
                support = int(counts[y:y + h, x:x + w][patch].min())
                extra.append(LogoMark((ox + int(x), oy + int(y), int(w), int(h)),
                                      support, self.samples, patch.astype(np.uint8).tobytes()))
        return marks + tuple(extra)


def build_logo_mask(frame_shape, marks, *, padding=2, feather=0) -> np.ndarray:
    """Render confirmed logo footprints as a full-frame uint8 mask.

    Padding includes antialiasing and soft edges in a binary mask. Optional
    feathering adds a graded fringe outside that hard mask for compositing.
    """
    if padding < 0 or feather < 0:
        raise ValueError("Mask padding and feathering must be nonnegative")
    height, width = frame_shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    for mark in marks:
        x, y, w, h = mark.box
        if not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
            raise ValueError("Logo footprint is outside the frame")
        footprint = np.frombuffer(mark.footprint, dtype=np.uint8).reshape(h, w)
        np.maximum(mask[y:y + h, x:x + w], footprint * 255, out=mask[y:y + h, x:x + w])
    if padding:
        size = 2 * padding + 1
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    if feather:
        size = 2 * feather + 1
        mask = np.maximum(mask, cv2.GaussianBlur(mask, (size, size), 0))
    return mask
