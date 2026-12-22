"""Bounded, patch-scoped video observations for Python and future MCP tools."""

from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import cv2
import numpy as np

from vidutils.episode.episode_title_finder import Box, Region
from vidutils.breaks.locate_breaks import PreparedReference
from vidutils.core.video_sampling import sample_video
from vidutils.episode.temporal_glyphs import composite_gray_frames, glyph_response


Patch = tuple[float, float, float, float]
FULL_FRAME: Patch = (0, 0, 1, 1)


@dataclass(frozen=True)
class AnchorHit:
    seconds: float
    pts: int
    distance: float


@dataclass(frozen=True)
class Transition:
    kind: str
    start: float
    end: float
    start_luma: float
    end_luma: float


@dataclass(frozen=True)
class GlyphTrack:
    start: float
    end: float
    box: Box
    frame_count: int
    representative_seconds: tuple[float, ...]
    persistent_pixels: int
    background_change: float


def gray_patch(image, patch):
    x0, y0, x1, y1 = Region("", patch).pixels(image)
    gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return gray, (x0, y0, x1, y1)


def find_landmark(video: Path, reference: Path, window: tuple[float, float], *,
                  patch: Patch = FULL_FRAME, interval: float = .2,
                  max_distance: float = 600, limit: int = 5):
    """Return the best sampled hits, with the same patch applied to both images."""
    if limit < 1 or max_distance < 0:
        raise ValueError("Expected a positive hit limit and nonnegative distance")
    template = cv2.imread(str(reference))
    if template is None:
        raise ValueError(f"Cannot read reference image: {reference}")

    def comparison(image):
        gray, _ = gray_patch(image, patch)
        return cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)

    template = comparison(template)
    shifts = range(-2, 3)
    prepared = PreparedReference.from_boxes(np.stack([
        np.roll(template, (dy, dx), axis=(0, 1)) for dy in shifts for dx in shifts
    ]))
    hits = []
    for frame in sample_video(video, *window, interval):
        distance = prepared.minimum_mse(comparison(frame.image), True)
        if distance <= max_distance:
            hits.append(AnchorHit(frame.seconds, frame.pts, distance))
    return tuple(sorted(hits, key=lambda hit: (hit.distance, hit.seconds))[:limit])


def detect_transitions(trace, *, min_luma_change=12, min_duration=.2, dark_luma=10):
    """Find sustained monotonic ramps and near-black intervals in a luma trace."""
    events = []
    run = []
    direction = 0
    dark = []

    def finish_ramp():
        if not run:
            return
        start, initial = run[0]
        end, final = run[-1]
        if len(run) >= 4 and end - start >= min_duration and abs(final - initial) >= min_luma_change:
            events.append(Transition("fade_in" if direction > 0 else "fade_out",
                                     start, end, initial, final))

    def finish_dark():
        if dark and dark[-1][0] - dark[0][0] >= min_duration:
            events.append(Transition("dark_interval", dark[0][0], dark[-1][0],
                                     dark[0][1], dark[-1][1]))

    previous = None
    for seconds, luma in trace:
        point = seconds, luma
        if luma <= dark_luma:
            dark.append(point)
        else:
            finish_dark()
            dark.clear()
        if previous is not None:
            delta = luma - previous[1]
            step = 1 if delta > .5 else -1 if delta < -.5 else 0
            if step != direction:
                finish_ramp()
                run = [previous] if step else []
                direction = step
            if step:
                run.append(point)
        previous = point
    finish_ramp()
    finish_dark()
    return tuple(sorted(events, key=lambda event: (event.start, event.end)))


def scan_transitions(video: Path, window: tuple[float, float], *,
                     patch: Patch = FULL_FRAME, interval: float = .08,
                     min_luma_change=12, min_duration=.2, dark_luma=10):
    trace = [(frame.seconds, float(gray_patch(frame.image, patch)[0].mean()))
             for frame in sample_video(video, *window, interval)]
    return detect_transitions(trace, min_luma_change=min_luma_change, min_duration=min_duration,
                              dark_luma=dark_luma)


def composite_glyphs(video: Path, window: tuple[float, float], *, patch: Patch = FULL_FRAME,
                     interval: float = .2, min_fraction: float = .7, max_frames: int = 120):
    """Render persistent bright strokes as dark text on white for OCR.

    The returned BGR image uses patch-local coordinates at source resolution.
    """
    return composite_glyphs_with_samples(video, window, patch=patch, interval=interval,
                                         min_fraction=min_fraction, max_frames=max_frames)[0]


def composite_glyphs_with_samples(video: Path, window: tuple[float, float], *, patch: Patch = FULL_FRAME,
                                  interval: float = .2, min_fraction: float = .7, max_frames: int = 120):
    """Build a glyph composite and retain actual source timestamps and PTS."""
    if not 0 < min_fraction <= 1 or max_frames < 2:
        raise ValueError("Expected a persistence fraction in (0, 1] and at least two frames")
    with_samples = sample_video(video, *window, interval)
    samples = []
    try:
        frames = []
        for frame in islice(with_samples, max_frames):
            frames.append(gray_patch(frame.image, patch)[0])
            samples.append((frame.seconds, frame.pts, frame.image.shape[:2]))
    finally:
        with_samples.close()
    if len(frames) < 2:
        raise ValueError("At least two sampled frames are required to build a composite")
    return composite_gray_frames(frames, min_fraction=min_fraction), samples


def track_glyphs(video: Path, window: tuple[float, float], *,
                 patch: Patch = FULL_FRAME, interval: float = .2,
                 min_frames: int = 3, min_overlap: float = .35):
    """Find persistent bright strokes within a patch, regardless of OCR output."""
    if min_frames < 2 or not 0 < min_overlap <= 1:
        raise ValueError("Expected at least two frames and overlap in (0, 1]")
    tracks = []
    run = []
    tolerance = np.ones((3, 3), dtype=np.uint8)
    votes = None
    background_change = 0.0

    def finish():
        if len(run) < min_frames:
            return
        persistent = votes >= np.ceil(.7 * len(run))
        y, x = np.where(persistent)
        if len(x) < 25:
            return
        x0, y0, _, _ = bounds
        reps = tuple(run[i] for i in (0, len(run) // 2, len(run) - 1))
        tracks.append(GlyphTrack(run[0], run[-1],
                                 (x0 + int(x.min()), y0 + int(y.min()),
                                  x0 + int(x.max()) + 1, y0 + int(y.max()) + 1),
                                 len(run), reps, len(x), background_change / (len(run) - 1)))

    previous_gray = None
    for frame in sample_video(video, *window, interval):
        gray, bounds = gray_patch(frame.image, patch)
        strokes = glyph_response(gray) >= 35
        if run:
            core = (votes >= np.ceil(.7 * len(run))).astype(np.uint8)
            near_core = cv2.dilate(core, tolerance) > 0
            overlap = np.count_nonzero(strokes & near_core)
            union_size = max(np.count_nonzero(strokes), np.count_nonzero(core))
            if overlap < max(25, min_overlap * union_size):
                finish()
                run.clear()
                background_change = 0.0
            else:
                background = ~(strokes | near_core)
                if background.any():
                    background_change += float(cv2.absdiff(gray, previous_gray)[background].mean())
        if not run:
            votes = np.zeros(gray.shape, dtype=np.int32)
        if np.count_nonzero(strokes) >= 25:
            run.append(frame.seconds)
            votes += strokes
        previous_gray = gray
    if run:
        finish()
    return tuple(tracks)
