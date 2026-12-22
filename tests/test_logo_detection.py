from pathlib import Path

import numpy as np

from vidutils.crop.crop_area_detection import CropDetector, resolve_crop
from vidutils.crop.crop_video import SampledFrame, analyze_video_frames
from vidutils.crop.logo_detection import LogoDetector, LogoMark, build_logo_mask


def _scenes(*, logo_over_picture=False, subtitle=False):
    for index in range(12):
        frame = np.full((192, 320), 80 + index * 5, dtype=np.uint8)
        if not logo_over_picture:
            frame[:32] = frame[-32:] = 0
        frame[5:16, 276:281] = 240
        frame[5:16, 287:294] = 240
        if subtitle and index == 6:
            frame[22:35, 146:152] = 240
        yield SampledFrame(index * 100, frame)


def test_logo_cannot_hide_real_subtitle_in_same_frame():
    crop, logo = CropDetector(), LogoDetector()
    for frame in _scenes(subtitle=True):
        crop.observe(frame)
        logo.observe(frame)
    matches = logo.finish()
    assert len(matches) == 2
    evidence = crop.finish()
    assert resolve_crop(evidence).edges["top"].recommended_crop == 0
    result = resolve_crop(evidence, logos=matches)
    assert result.edges["top"].recommended_crop == 17
    assert result.edges["top"].subtitle_cap_before_logos == 0
    assert result.edges["top"].subtitle_frame == 600
    assert result.ignored_logo_marks == 24


def test_logo_detector_also_finds_overlay_over_picture():
    logo = LogoDetector()
    for frame in _scenes(logo_over_picture=True):
        logo.observe(frame)
    assert len(logo.finish()) == 2


def test_logo_recovers_persistent_core_of_a_component_with_varying_width():
    logo = LogoDetector()
    for index, frame in enumerate(_scenes()):
        frame.gray[6:15, 298:302 + index % 3] = 240
        logo.observe(frame)
    mask = build_logo_mask((192, 320), logo.finish(), padding=0)
    assert np.all(mask[6:15, 298:302] == 255)


def test_logo_mask_uses_footprint_and_configurable_soft_edges():
    footprint = np.eye(3, dtype=np.uint8)
    mark = LogoMark((4, 4, 3, 3), 8, 10, footprint.tobytes())
    exact = build_logo_mask((12, 12), [mark], padding=0)
    assert np.array_equal(exact[4:7, 4:7], footprint * 255)
    assert np.count_nonzero(exact) == 3
    padded = build_logo_mask((12, 12), [mark], padding=1)
    assert padded[4, 3] == 255
    soft = build_logo_mask((12, 12), [mark], padding=1, feather=1)
    assert 0 < soft[4, 2] < 255
    assert soft[4, 4] == 255


def test_wrapper_dispatches_same_decoded_frames_to_named_detectors():
    class Collector:
        def __init__(self):
            self.frames = []

        def observe(self, frame):
            self.frames.append(frame)

        def finish(self):
            return self.frames

    clip = Path(__file__).resolve().parents[1] / "data" / "Jeremiah - VHS tilt band example 1.mkv"
    result = analyze_video_frames(clip, {"one": Collector(), "two": Collector()}, sample_count=8)
    first, second = result.results.values()
    assert result.sampled and len(first) == len(second) == 8
    assert all(a is b and a.gray is b.gray for a, b in zip(first, second))
    assert [frame.index for frame in first] == sorted({frame.index for frame in first})
