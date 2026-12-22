"""Search a bounded video window for title evidence and rank a season catalog."""

from collections import defaultdict, deque
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import islice
from math import ceil, floor
from pathlib import Path
from typing import Callable, Iterable
import unicodedata

import cv2
import numpy as np

from vidutils.core.video_sampling import sample_video
from vidutils.episode.temporal_glyphs import composite_gray_frames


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
    source_seconds: tuple[float, ...] = ()
    method: str = "frame"
    evidence_file: str | None = None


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


def levenshtein_distance(left: str, right: str) -> int:
    """Minimum number of single-character insertions, deletions or substitutions."""
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, 1):
        current = [i]
        for j, right_char in enumerate(right, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (left_char != right_char)))
        previous = current
    return previous[-1]


def compare_text_suggestions(suggestions: list[str], observations: dict[str, list[str]],
                             max_results: int = 5, rank_by: str = "similarity") -> dict:
    """Find the best observed group per suggestion and best suggestion per group."""
    if not 1 <= max_results <= 100:
        raise ValueError("max_results must be between 1 and 100")
    if rank_by not in ("similarity", "edit_similarity"):
        raise ValueError("rank_by must be similarity or edit_similarity")
    normalized_suggestions = [(text, normalize_title(text)) for text in suggestions]
    normalized_suggestions = [(text, normalized) for text, normalized in normalized_suggestions if normalized]
    if not normalized_suggestions:
        raise ValueError("Supply at least one nonempty text suggestion")
    matches = []
    by_suggestion = {}
    for observation_id, variants in observations.items():
        best = None
        for observed in variants:
            normalized_observed = normalize_title(observed)
            if not normalized_observed:
                continue
            for suggestion, normalized_suggestion in normalized_suggestions:
                comparison = SequenceMatcher(None, normalized_observed, normalized_suggestion, autojunk=False)
                similarity = comparison.ratio()
                distance = levenshtein_distance(normalized_observed, normalized_suggestion)
                edit_similarity = 1 - distance / max(len(normalized_observed), len(normalized_suggestion))
                changes = [{"observed": normalized_observed[a:b], "suggested": normalized_suggestion[c:d],
                            "operation": operation}
                           for operation, a, b, c, d in comparison.get_opcodes() if operation != "equal"]
                match = {"observation_id": observation_id, "observed_text": observed, "suggestion": suggestion,
                         "similarity": similarity, "edit_distance": distance,
                         "edit_similarity": edit_similarity, "differences": changes}
                if best is None or match[rank_by] > best[rank_by]:
                    best = match
                if suggestion not in by_suggestion or match[rank_by] > by_suggestion[suggestion][rank_by]:
                    by_suggestion[suggestion] = match
        if best is not None:
            matches.append(best)
    return {"rank_by": rank_by, "matches": sorted(matches, key=lambda match: -match[rank_by])[:max_results],
            "suggestion_matches": sorted(by_suggestion.values(), key=lambda match: -match[rank_by])}


def scan_text(video: Path, window: tuple[float, float], regions: Iterable[Region],
              engines: dict[str, Engine], *, interval: float = .5, max_frames: int = 240,
              dark_background_only: bool = False, temporal: bool = False,
              prepare=None, evidence_sink=None, max_ocr_calls: int | None = None, on_sample=None,
              on_observation=None):
    """Return OCR observations with source-pixel boxes, plus frame and call counts."""
    regions = tuple(regions)
    if max_frames < 1 or not regions:
        raise ValueError("Provide at least one region and a positive frame budget")
    if max_ocr_calls is not None and max_ocr_calls < 1:
        raise ValueError("OCR call budget must be positive")
    missing = {region.language for region in regions} - engines.keys()
    if missing:
        raise ValueError(f"Missing OCR engines for {sorted(missing)}")
    observations = []
    frames = calls = 0
    history = deque(maxlen=3)

    def read_crop(sample, region, bounds, image, method, source_seconds):
        nonlocal calls
        if max_ocr_calls is not None and calls >= max_ocr_calls:
            return None
        x0, y0, x1, y1 = bounds
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        low, high, _, _ = cv2.minMaxLoc(gray)
        if high - low < 20:
            return None
        crop = image
        offset_x = offset_y = 0
        if prepare is not None:
            prepared = prepare(image)
            if prepared is None:
                return None
            crop, (offset_x, offset_y, _, _) = prepared
        crop = np.ascontiguousarray(crop)
        calls += 1
        evidence_file = None
        if evidence_sink is not None:
            evidence_file = evidence_sink(sample, region, method, source_seconds, image, crop)
        lines = []
        for line in engines[region.language](crop):
            left, top, right, bottom = line.box
            left, top = max(0, left), max(0, top)
            right, bottom = min(crop.shape[1], right), min(crop.shape[0], bottom)
            if left < right and top < bottom and line.text.strip():
                lines.append(TextLine(line.text, (x0 + offset_x + left, y0 + offset_y + top,
                                                 x0 + offset_x + right, y0 + offset_y + bottom), line.confidence))
        if lines:
            return Observation(sample.seconds, sample.pts, region.language,
                               tuple(sorted(lines, key=lambda line: line.box[1])),
                               source_seconds, method, evidence_file)
        return None

    samples = sample_video(video, *window, interval)
    try:
        for sample in islice(samples, max_frames):
            if max_ocr_calls is not None and calls >= max_ocr_calls:
                break
            frames += 1
            if on_sample is not None:
                on_sample(sample)
            if dark_background_only:
                full_gray = cv2.cvtColor(sample.image, cv2.COLOR_BGR2GRAY)
                if np.mean(full_gray <= 45) < .9:
                    history.clear()
                    continue
            if temporal:
                # Coarse sampling must not mix distinct shots or erase short titles.
                while history and (sample.seconds - history[0].seconds > .75
                                   or sample.image.shape != history[0].image.shape):
                    history.popleft()
                history.append(sample)
            for region in regions:
                x0, y0, x1, y1 = region.pixels(sample.image)
                bounds = (x0, y0, x1, y1)
                crop = sample.image[y0:y1, x0:x1]
                observation = None
                if temporal and len(history) >= 2:
                    grayscale = [cv2.cvtColor(item.image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY) for item in history]
                    composite = composite_gray_frames(grayscale)
                    # The single-line cropper expects bright glyphs on black.
                    if prepare is not None:
                        composite = 255 - composite
                    observation = read_crop(sample, region, bounds, composite, "temporal",
                                            tuple(item.seconds for item in history))
                if observation is None:
                    observation = read_crop(sample, region, bounds, crop, "frame", (sample.seconds,))
                if observation is not None:
                    observations.append(observation)
                    if on_observation is not None:
                        def read_same_frame(extra_region):
                            bounds = extra_region.pixels(sample.image)
                            x0, y0, x1, y1 = bounds
                            return read_crop(sample, extra_region, bounds, sample.image[y0:y1, x0:x1],
                                             "frame", (sample.seconds,))

                        if on_observation(observation, read_same_frame):
                            return tuple(observations), frames, calls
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
