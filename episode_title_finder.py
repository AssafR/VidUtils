"""Search a bounded video window for title evidence and rank a season catalog."""

from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import islice
from math import ceil, floor
from pathlib import Path
from typing import Callable, Iterable
import unicodedata

import cv2
import numpy as np

from video_sampling import sample_video


Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Region:
    language: str
    bounds: tuple[float, float, float, float]

    def pixels(self, image: np.ndarray) -> Box:
        x0, y0, x1, y1 = self.bounds
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("Region must be a nonempty normalized rectangle")
        h, w = image.shape[:2]
        return floor(x0 * w), floor(y0 * h), ceil(x1 * w), ceil(y1 * h)


@dataclass(frozen=True)
class TextLine:
    text: str
    box: Box
    confidence: float


Engine = Callable[[np.ndarray], Iterable[TextLine]]


@dataclass(frozen=True)
class Observation:
    seconds: float
    pts: int
    language: str
    lines: tuple[TextLine, ...]


@dataclass(frozen=True)
class Alias:
    text: str
    language: str
    source: str
    inferred: bool = False


@dataclass(frozen=True)
class Episode:
    id: str
    title: str
    aliases: tuple[Alias, ...] = ()


@dataclass(frozen=True)
class Candidate:
    episode: Episode
    score: float
    support: tuple[Observation, ...]
    strongest: Observation
    documented: bool


@dataclass(frozen=True)
class SearchResult:
    episode: Episode | None
    reason: str
    candidates: tuple[Candidate, ...]
    observations: tuple[Observation, ...]
    sampled_frames: int
    ocr_calls: int


def paddle_lines(engine) -> Engine:
    """Adapt the prediction contract shared by PaddleOCR and the Hebrew adapter."""
    def recognize(image):
        for result in engine.predict_iter(image):
            polygons = result.get("rec_polys")
            if polygons is None:
                polygons = result["dt_polys"]
            for poly, text, score in zip(
                polygons, result["rec_texts"], result["rec_scores"], strict=True
            ):
                xs, ys = zip(*poly)
                yield TextLine(str(text), (floor(min(xs)), floor(min(ys)),
                                           ceil(max(xs)) + 1, ceil(max(ys)) + 1), float(score))
    return recognize


def normalize_title(text: str) -> str:
    """Keep logical Unicode order and retain digits that distinguish multipart titles."""
    parts = []
    for char in unicodedata.normalize("NFKD", text.casefold()):
        kind = unicodedata.category(char)
        if kind.startswith("M") or kind == "Cf":
            continue
        parts.append(char if char.isalnum() else " ")
    return " ".join("".join(parts).split())


def scan_text(video: Path, window: tuple[float, float], regions: Iterable[Region],
              engines: dict[str, Engine], *, interval: float = .5, max_frames: int = 240):
    """Return OCR observations with source-pixel boxes, plus frame and call counts."""
    regions = tuple(regions)
    if max_frames < 1 or not regions:
        raise ValueError("Provide at least one region and a positive frame budget")
    missing = {region.language for region in regions} - engines.keys()
    if missing:
        raise ValueError(f"Missing OCR engines for {sorted(missing)}")
    observations = []
    frames = calls = 0
    samples = sample_video(video, *window, interval)
    try:
        for sample in islice(samples, max_frames):
            frames += 1
            for region in regions:
                x0, y0, x1, y1 = region.pixels(sample.image)
                crop = sample.image[y0:y1, x0:x1]
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                # Ignore flat or near-flat crops, such as black between shots.
                low, high, _, _ = cv2.minMaxLoc(gray)
                if high - low < 20:
                    continue
                calls += 1
                lines = []
                for line in engines[region.language](np.ascontiguousarray(crop)):
                    left, top, right, bottom = line.box
                    left, top = max(0, left), max(0, top)
                    right, bottom = min(x1 - x0, right), min(y1 - y0, bottom)
                    if left < right and top < bottom and line.text.strip():
                        lines.append(TextLine(line.text, (x0 + left, y0 + top,
                                                         x0 + right, y0 + bottom), line.confidence))
                if lines:
                    observations.append(Observation(sample.seconds, sample.pts, region.language,
                                                    tuple(sorted(lines, key=lambda line: line.box[1]))))
    finally:
        samples.close()
    return tuple(observations), frames, calls


def rank_episodes(observations: Iterable[Observation], catalog: Iterable[Episode],
                  *, min_similarity: float = .82, min_confidence: float = .45):
    """Score single or consecutive OCR lines against aliases in the same language."""
    texts = defaultdict(list)
    for observation in observations:
        lines = observation.lines
        for start in range(len(lines)):
            for count in range(1, min(3, len(lines) - start) + 1):
                group = lines[start:start + count]
                confidence = min(line.confidence for line in group)
                text = normalize_title(" ".join(line.text for line in group))
                if text and confidence >= min_confidence:
                    texts[observation.language].append((text, confidence, observation))
    candidates = []
    for episode in catalog:
        support = {}
        matches = set()
        documented = False
        for alias in (Alias(episode.title, "en", "catalog"), *episode.aliases):
            title = normalize_title(alias.text)
            if not title:
                continue
            for text, confidence, observation in texts[alias.language]:
                similarity = SequenceMatcher(None, title, text, autojunk=False).ratio()
                if similarity < min_similarity:
                    continue
                score = similarity * (.85 + .15 * confidence) * (.85 if alias.inferred else 1)
                documented |= not alias.inferred
                matches.add(observation.language)
                key = (observation.pts, observation.language)
                if key not in support or score > support[key][0]:
                    support[key] = (score, observation)
        if support:
            strongest, evidence = max(support.values(), key=lambda item: item[0])
            candidates.append(Candidate(episode, strongest + .03 * (len(matches) - 1),
                                        tuple(obs for _, obs in support.values()), evidence, documented))
    return tuple(sorted(candidates, key=lambda item: (-item.score, item.episode.id)))


def find_episode_title(video: Path, window: tuple[float, float], regions: Iterable[Region],
                       catalog: Iterable[Episode], engines: dict[str, Engine], *,
                       interval: float = .5, max_frames: int = 240) -> SearchResult:
    catalog = tuple(catalog)
    if not catalog or len({episode.id for episode in catalog}) != len(catalog):
        raise ValueError("Provide a nonempty catalog with unique episode IDs")
    observations, frames, calls = scan_text(video, window, regions, engines,
                                            interval=interval, max_frames=max_frames)
    candidates = rank_episodes(observations, catalog)
    episode = None
    if not candidates:
        reason = "no_catalog_evidence" if observations else "no_readable_text"
    elif not candidates[0].documented:
        reason = "unverified_alias"
    elif len(candidates) > 1 and candidates[0].score - candidates[1].score < .06:
        reason = "ambiguous_catalog_match"
    elif (len({obs.pts for obs in candidates[0].support}) < 2
          and len({obs.language for obs in candidates[0].support}) < 2):
        reason = "insufficient_corroboration"
    else:
        episode, reason = candidates[0].episode, "matched"
    return SearchResult(episode, reason, candidates, observations, frames, calls)


def save_evidence(video: Path, observation: Observation, output: Path) -> None:
    samples = sample_video(video, observation.seconds, observation.seconds, 1)
    try:
        sample = next(samples, None)
        if sample is None or sample.pts != observation.pts:
            raise ValueError("Could not replay the evidence frame")
        image = sample.image
        for line in observation.lines:
            x0, y0, x1, y1 = line.box
            cv2.rectangle(image, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 255), 2)
        # Exclusive creation also protects an existing source from overwrite.
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise OSError("Could not encode evidence PNG")
        with output.open("xb") as stream:
            stream.write(encoded.tobytes())
    finally:
        samples.close()
