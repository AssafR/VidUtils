from pathlib import Path

import cv2
import numpy as np
import pytest

import vidutils.episode.video_probes as video_probes
from vidutils.core.video_sampling import VideoSample


@pytest.mark.parametrize("levels,expected", [
    ([38, 30, 22, 14, 6, 6, 6, 6, 14, 22, 30, 38],
     ["fade_out", "dark_interval", "fade_in"]),
    ([38, 30, 22, 14, 11], ["fade_out"]),
    ([11, 14, 22, 30, 38], ["fade_in"]),
    ([38, 38, 6, 6], []),
])
def test_transition_sequences(levels, expected):
    events = video_probes.detect_transitions([(i / 10, level) for i, level in enumerate(levels)])
    assert [event.kind for event in events] == expected


def mock_samples(monkeypatch, images):
    monkeypatch.setattr(video_probes, "sample_video", lambda *_: (
        VideoSample(i / 5, i, image) for i, image in enumerate(images)
    ))


def test_lower_patch_retains_glyphs_across_a_background_change(monkeypatch):
    images = []
    for index in range(9):
        image = np.full((96, 192, 3), 30 if index < 4 else 90, dtype=np.uint8)
        if index < 6:
            cv2.putText(image, "TITLE", (42, 86), cv2.FONT_HERSHEY_SIMPLEX, .7, (240,) * 3, 2)
        images.append(image)
    mock_samples(monkeypatch, images)
    tracks = video_probes.track_glyphs(Path("video"), (0, 2), patch=(0, 2 / 3, 1, 1))
    track, = tracks
    assert (track.start, track.end, track.frame_count) == (0, 1, 6)
    assert track.background_change > 0
    assert track.box[1] >= 64
    assert track.representative_seconds == (0, .6, 1)
    assert not video_probes.track_glyphs(Path("video"), (0, 2), patch=(0, 0, 1, .5))


def test_landmark_ignores_changes_outside_patch(monkeypatch, tmp_path):
    image = np.zeros((96, 192, 3), dtype=np.uint8)
    cv2.circle(image, (96, 25), 15, (230,) * 3, -1)
    reference = tmp_path / "reference.png"
    assert cv2.imwrite(str(reference), image)
    altered = image.copy()
    altered[48:] = 255
    mock_samples(monkeypatch, [np.zeros_like(image), altered])
    hit, = video_probes.find_landmark(Path("video"), reference, (0, 1), patch=(0, 0, 1, .5))
    assert (hit.seconds, hit.distance) == (.2, 0)


def test_locate_breaks_band_mask_ignores_variable_code(tmp_path):
    from vidutils.breaks.locate_breaks import comparison_band_mask, prepare_reference
    from vidutils.core.utils import prepare_mse_comparison_box

    reference = np.zeros((192, 192, 3), dtype=np.uint8)
    cv2.putText(reference, "COPYRIGHT", (30, 55), cv2.FONT_HERSHEY_SIMPLEX, .6, (240,) * 3, 2)
    cv2.putText(reference, "LEGAL", (45, 140), cv2.FONT_HERSHEY_SIMPLEX, .6, (240,) * 3, 2)
    cv2.putText(reference, "4ADH14", (50, 96), cv2.FONT_HERSHEY_SIMPLEX, .6, (240,) * 3, 2)
    changed = reference.copy()
    changed[64:128] = 0
    cv2.putText(changed, "4ADH22", (50, 96), cv2.FONT_HERSHEY_SIMPLEX, .6, (240,) * 3, 2)
    path = tmp_path / "reference.png"
    assert cv2.imwrite(str(path), reference)
    mask = comparison_band_mask((1/3, 2/3), 2)
    unmasked = prepare_reference(path, 2)
    masked = prepare_reference(path, 2, mask)
    frame = prepare_mse_comparison_box(changed)
    assert unmasked.minimum_mse(frame, False) > 0
    assert masked.minimum_mse(frame[mask][None, :], True) == pytest.approx(0, abs=1e-5)
    changed[48:63, 48:144] = 0
    frame = prepare_mse_comparison_box(changed)
    assert masked.minimum_mse(frame[mask][None, :], False) > 0


def test_composite_keeps_glyph_and_discards_transient_bright_mark(monkeypatch):
    images = []
    for index in range(5):
        image = np.full((96, 192, 3), 35 + index * 15, dtype=np.uint8)
        cv2.putText(image, "TITLE", (42, 86), cv2.FONT_HERSHEY_SIMPLEX, .7, (240,) * 3, 2)
        if index == 0:
            image[73:78, 155:160] = 245
        images.append(image)
    mock_samples(monkeypatch, images)
    result = video_probes.composite_glyphs(Path("video"), (0, 1), patch=(0, 2 / 3, 1, 1))
    assert result.shape == (32, 192, 3)
    assert np.count_nonzero(result[:, 40:110, 0] < 128) > 70
    assert np.all(result[:, 150:165] == 255)
