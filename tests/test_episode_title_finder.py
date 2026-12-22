"""One-season feasibility test using real video decoding and a stub OCR engine."""

from hashlib import sha256
from dataclasses import asdict

import av
import cv2
import numpy as np
import pytest
import vidutils.episode.episode_title_finder as episode_title_finder

from vidutils.episode.episode_search_story import render_story
from vidutils.breaks.investigate_mse import collect_samples
from vidutils.episode.episode_title_finder import (
    Alias, Episode, Observation, Region, TextLine, find_episode_title, rank_episodes, save_evidence, scan_text,
)
from vidutils.core.video_sampling import VideoSample


CATALOG = {"S01E01": "FIRST LIGHT", "S01E02": "SECOND WIND"}
FPS = 4
OCR_BUDGET = 12


def test_dark_background_filter_skips_dialogue_and_blank_frames(monkeypatch):
    title = np.zeros((100, 100, 3), dtype=np.uint8)
    title[75:79, 30:70] = 255
    blank = np.zeros_like(title)
    dialogue = np.full_like(title, 120)
    dialogue[75:79, 30:70] = 255

    def samples(*args):
        for seconds, frame in enumerate((dialogue, blank, title)):
            yield VideoSample(seconds, seconds, frame)

    monkeypatch.setattr(episode_title_finder, "sample_video", samples)
    engine = lambda crop: [TextLine("title", (30, 5, 70, 9), .9)]
    observations, frames, calls = scan_text(
        None, (0, 2), [Region("he", (0, .7, 1, 1))], {"he": engine},
        dark_background_only=True,
    )
    assert frames == 3 and calls == 1
    assert [obs.seconds for obs in observations] == [2]


def test_temporal_fallback_and_coarse_samples(monkeypatch):
    image = np.zeros((96, 192, 3), dtype=np.uint8)
    cv2.putText(image, "TITLE", (42, 86), cv2.FONT_HERSHEY_SIMPLEX, .7, (240,) * 3, 2)

    def samples(video, start, end, interval):
        for i in range(3):
            yield VideoSample(i * interval, i, image.copy())

    def recognize(crop):
        # The stub only understands the raw bright-on-black text.
        if crop.mean() < 50:
            yield TextLine("TITLE", (1, 1, 100, 20), .9)

    monkeypatch.setattr(episode_title_finder, "sample_video", samples)
    region = Region("en", (0, 2/3, 1, 1))
    observations, frames, calls = scan_text(None, (0, 2), [region], {"en": recognize},
                                            interval=.2, temporal=True)
    assert frames == 3 and calls == 5
    assert all(obs.method == "frame" for obs in observations)
    observations, frames, calls = scan_text(None, (0, 4), [region], {"en": recognize},
                                            interval=2, temporal=True)
    assert frames == calls == 3
    assert all(obs.method == "frame" for obs in observations)


def test_ocr_budget_counts_only_actual_recognition_calls(monkeypatch):
    blank = np.zeros((96, 192, 3), dtype=np.uint8)
    title = blank.copy()
    cv2.putText(title, "TITLE", (42, 86), cv2.FONT_HERSHEY_SIMPLEX, .7, (240,) * 3, 2)

    def samples(*args):
        for i, image in enumerate((blank, title, title)):
            yield VideoSample(i * .5, i, image)

    monkeypatch.setattr(episode_title_finder, "sample_video", samples)
    seen = []
    observations, frames, calls = scan_text(
        None, (0, 1), [Region("en", (0, 2/3, 1, 1))],
        {"en": lambda _: [TextLine("TITLE", (1, 1, 100, 20), .9)]},
        max_ocr_calls=1, on_sample=lambda sample: seen.append(sample.seconds),
    )
    assert frames == 2 and calls == 1 and seen == [0, .5]
    assert len(observations) == 1 and observations[0].seconds == .5


def render_title(image, title):
    cv2.putText(image, title, (8, 40), cv2.FONT_HERSHEY_SIMPLEX, .6, (255,) * 3, 1)


@pytest.mark.parametrize(
    ("title_at", "expected"),
    [(2.0, "S01E01"), (3.5, "S01E02"), (None, None)],
    ids=["expected-title", "displaced-title", "misleading-subtitle"],
)
def test_episode_title_evidence(tmp_path, title_at, expected):
    video = tmp_path / "capture.mkv"
    reference = tmp_path / "landmark.png"
    landmark = np.zeros((96, 192, 3), dtype=np.uint8)
    cv2.circle(landmark, (96, 45), 25, (230, 230, 230), -1)
    assert cv2.imwrite(str(reference), landmark)

    with av.open(str(video), "w") as container:
        stream = container.add_stream("ffv1", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = 192, 96, "bgr0"
        for index in range(5 * FPS):
            seconds = index / FPS
            image = np.full_like(landmark, 40)
            if seconds == 1:
                image = landmark
            else:
                # Dialogue mimics the other catalog title in the subtitle band.
                cv2.putText(image, CATALOG["S01E02" if expected == "S01E01" else "S01E01"],
                            (8, 85), cv2.FONT_HERSHEY_SIMPLEX, .5, (210,) * 3, 1)
                if title_at is not None and title_at <= seconds < title_at + .5:
                    render_title(image, CATALOG[expected])
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="bgr24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    original = sha256(video.read_bytes()).digest()

    rows = collect_samples(video, [reference], [1.0], window_s=.75,
                           sample_interval_s=1 / FPS, max_pixel_shift=0)
    hits = [float(row["frame_s"]) for row in rows if float(row["mse"]) == 0]
    assert hits == [1.0]
    anchor = hits[0]

    english_templates = {}
    for title in CATALOG.values():
        template = np.full((32, 192, 3), 40, dtype=np.uint8)
        cv2.putText(template, title, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, .6, (255,) * 3, 1)
        english_templates[title] = template

    def english_ocr(crop):
        for title, template in english_templates.items():
            if np.array_equal(crop, template):
                yield TextLine(title, (8, 2, 170, 20), .95)

    def hebrew_ocr(crop):
        if crop.max() == 210:
            yield TextLine("שורת דיאלוג", (8, 2, 170, 20), .95)

    catalog = [Episode(key, title, (Alias("שורת דיאלוג", "he", "synthetic", True),)
                       if key == "S01E02" else ()) for key, title in CATALOG.items()]
    result = find_episode_title(
        video, (anchor + .5, anchor + 3.25),
        [Region("en", (0, .25, 1, 56 / 96)), Region("he", (0, .75, 1, 1))],
        catalog, {"en": english_ocr, "he": hebrew_ocr}, interval=.25, max_frames=OCR_BUDGET,
    )
    assert (result.episode.id if result.episode else None) == expected
    assert result.sampled_frames == OCR_BUDGET
    assert any(obs.language == "he" for obs in result.observations)
    story = render_story(asdict(result), other_limit=1)
    assert f"{OCR_BUDGET} frames" in story
    assert "שורת דיאלוג" in story
    assert "observations omitted" in story
    if expected:
        assert f"The search identified {expected}" in story
        assert f"00:00:{title_at:06.3f} [en]" in story
        candidate = result.candidates[0]
        english = [obs for obs in candidate.support if obs.language == "en"]
        assert [obs.seconds for obs in english] == [title_at, title_at + .25]
        assert english[0].lines[0].box == (8, 26, 170, 44)
        evidence_path = tmp_path / "search-evidence.png"
        save_evidence(video, candidate.strongest, evidence_path)
        assert cv2.imread(str(evidence_path)).shape == landmark.shape
    else:
        assert result.reason == "unverified_alias"
        assert "The search was unresolved." in story
        assert "inferred alias" in story

    assert sha256(video.read_bytes()).digest() == original


def test_bilingual_title_and_multiline_english_score_together():
    episode = Episode("S01E01", "First Light", (Alias("אור ראשון", "he", "title card"),))
    box = (0, 0, 40, 10)
    english = Observation(3, 3000, "en", (TextLine("First", box, .98), TextLine("Light", box, .98)))
    hebrew = Observation(3, 3000, "he", (TextLine("אוֹר ראשון", box, .98),))
    candidate, = rank_episodes([english, hebrew], [episode])
    assert set(candidate.support) == {english, hebrew}
    assert candidate.score > rank_episodes([english], [episode])[0].score
