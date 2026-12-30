import shutil
import subprocess
import wave

import av
import numpy as np
import pytest

from vidutils.audio.audio_channel_analysis import AudioAnalysis, _bleed_consensus, analyze_audio
from vidutils.vhs.vhs_ffmpeg_plan import VideoParameters, build_encode_command


def test_channel_switch_before_first_midpoint_keeps_both_sides(tmp_path):
    rate = 8000
    samples = np.zeros((rate * 40, 2), dtype="<i2")
    noise = np.random.default_rng(34).integers(-5000, 5000, size=len(samples))
    samples[:rate, 0] = noise[:rate]
    samples[rate:, 1] = noise[rate:]
    path = tmp_path / "switch.wav"
    with wave.open(str(path), "wb") as output:
        output.setparams((2, 2, rate, 0, "NONE", ""))
        output.writeframes(samples.tobytes())
    assert analyze_audio(path).result == "separate"


def test_dominant_channel_fallback_still_requires_copy_evidence_and_no_reversal():
    strong = (1, .91, True)
    levels = [(1, True)] * 18 + [(1, False)] * 2
    votes = [strong] * 8 + [None] * 12
    assert _bleed_consensus(votes, False, channel_levels=levels) == (1, 8, .91, 8)
    assert _bleed_consensus([None] + votes[1:], False, channel_levels=levels) is None
    assert _bleed_consensus(votes, True, channel_levels=levels) is None
    assert _bleed_consensus(votes, False, channel_levels=levels[:-1] + [(0, False)]) is None
    assert _bleed_consensus(votes, False, channel_levels=levels[1:] + [(1, False)]) is None


@pytest.mark.parametrize("empty", [False, True])
def test_ffmpeg_handles_unflagged_aac_and_rejects_empty_tracks(tmp_path, empty):
    if not shutil.which("ffmpeg"):
        pytest.skip("Requires FFmpeg")
    source = tmp_path / "legacy.mkv"
    output = tmp_path / "delivery.mkv"
    with av.open(str(source), "w") as mux:
        video = mux.add_stream("ffv1", rate=25)
        video.width, video.height = 64, 48
        sound = mux.add_stream("aac", rate=48000, layout="stereo")
        for i in range(25):
            frame = av.VideoFrame.from_ndarray(np.zeros((48, 64, 3), np.uint8), format="rgb24")
            frame.pts = i
            for packet in video.encode(frame):
                mux.mux(packet)
        for packet in video.encode(None):
            mux.mux(packet)
        if not empty:
            noise = np.random.default_rng(34).normal(0, .1, (2, 48000)).astype("float32")
            block = av.AudioFrame.from_ndarray(noise, format="fltp", layout="stereo")
            block.sample_rate = 48000
            block.pts = 0
            for packet in [*sound.encode(block), *sound.encode(None)]:
                packet.is_keyframe = False
                mux.mux(packet)
    with av.open(str(source)) as media:
        original = [p for p in media.demux(audio=0) if p.size]
        assert bool(original) == (not empty)
        assert all(not p.is_keyframe for p in original)
    command = list(build_encode_command(source, output, VideoParameters(("setfield=prog",), ""),
                                        audio=AudioAnalysis("aac", 2, "separate")))
    # Exercise the shared delivery plan on CPU-only test machines.
    command[command.index("-c:v"):command.index("-c:a")] = ["-c:v", "ffv1"]
    result = subprocess.run(command, capture_output=True, timeout=20)
    if empty:
        assert result.returncode != 0
    else:
        assert result.returncode == 0, result.stderr
        with av.open(str(output)) as media:
            assert [bytes(p) for p in media.demux(audio=0) if p.size] == [bytes(p) for p in original]


def test_bleed_majority_accepts_uncertainty_but_not_conflicting_audio():
    right = (1, .92, True)
    votes = [right] * 7 + [None]
    assert _bleed_consensus(votes, False) == (1, 7, .92, 7)
    assert _bleed_consensus(votes, True) is None
    assert _bleed_consensus([right] * 7 + [(0, .90, True)], False) is None
    assert _bleed_consensus([right] * 5 + [None] * 3, False) is None


def test_house_02_pattern_passes_only_with_consistent_measurable_copy_evidence():
    strong, weak = (1, .88, True), (1, .82, False)
    votes = [strong] * 6 + [weak] * 6 + [None]
    assert _bleed_consensus(votes, False) == (1, 6, .88, 12)
    assert _bleed_consensus([strong] * 6 + [weak] * 5 + [None] * 2, False) is None
    assert _bleed_consensus([strong] * 6 + [(1, None, False)] * 6 + [None], False) is None
    assert _bleed_consensus(votes, True) is None


@pytest.mark.parametrize(("kind", "result"), [
    ("mono", "mono"), ("dual-mono", "mono"), ("uneven-dual-mono", "mono"),
    ("stereo", "separate"), ("changing-balance", "separate"),
    ("opposite-phase", "separate"), ("one-silent", "one_active_channel"),
    ("left-silent", "one_active_channel"), ("quiet-stereo", "separate"),
    ("silent", "inconclusive"),
    ("small-delay", "near_mono"), ("changing-delay", "separate"),
    ("quiet-copy-with-bleed", "mono_with_bleed"),
])
def test_classifies_sampled_pcm_audio(tmp_path, kind, result):
    rate = 8000
    t = np.arange(5 * rate) / rate
    left = np.sin(2 * np.pi * 230 * t) * 12000
    right = np.sin(2 * np.pi * 370 * t) * 12000 if kind == "stereo" else left.copy()
    if kind == "opposite-phase":
        right = -.5 * left
    if kind == "uneven-dual-mono":
        right = .35 * left
    if kind == "changing-balance":
        right = np.where(t % 1 < .5, .35, 1) * left
    if kind == "one-silent":
        right[:] = 0
    if kind == "left-silent":
        left[:] = 0
    if kind == "quiet-stereo":
        right = np.sin(2 * np.pi * 370 * t) * 180
    if kind in ("small-delay", "changing-delay"):
        left = np.random.default_rng(7).normal(0, 3500, size=t.size)
        right = np.roll(left, 2)
        if kind == "changing-delay":
            right[t >= 2] = np.roll(left, 4)[t >= 2]
    if kind == "quiet-copy-with-bleed":
        rng = np.random.default_rng(13)
        right = rng.normal(0, 5000, size=t.size)
        left = .14 * np.roll(right, 2) + rng.normal(0, 300, size=t.size)
    if kind == "silent":
        left[:] = right[:] = 0
    samples = left if kind == "mono" else np.column_stack((left, right))
    path = tmp_path / "sample.wav"
    with wave.open(str(path), "wb") as output:
        output.setparams((1 if kind == "mono" else 2, 2, rate, 0, "NONE", ""))
        output.writeframes(samples.astype("<i2").tobytes())
    evidence = analyze_audio(path)
    assert evidence.result == result
    if kind == "quiet-copy-with-bleed":
        assert evidence.active_channel == 1 and evidence.aligned_correlation >= .85
    if kind in ("one-silent", "left-silent"):
        assert evidence.active_channel == (1 if kind == "left-silent" else 0)
    if kind == "small-delay":
        assert evidence.delay_samples == 2
        assert evidence.sample_rate == rate
        assert evidence.aligned_correlation > .999
    if kind in ("dual-mono", "uneven-dual-mono", "stereo"):
        assert evidence.checked_windows >= 3


@pytest.mark.parametrize(("audio", "encoder", "normalize"), [
    (AudioAnalysis("aac", 2, "mono"), "aac", True),
    (AudioAnalysis("mp2", 2, "near_mono", 4, .15, 2, 48000, .995), "aac", True),
    (AudioAnalysis("mp2", 2, "one_active_channel", active_channel=1), "aac", True),
    (AudioAnalysis("mp2", 2, "mono_with_bleed", active_channel=1), "aac", True),
    (AudioAnalysis("aac", 2, "separate"), "copy", False),
    (AudioAnalysis("aac", 2, "inconclusive"), "copy", False),
    (AudioAnalysis("ac3", 6, "separate"), "aac", False),
    (AudioAnalysis(None, None, "absent"), None, False),
])
def test_audio_delivery_arguments(tmp_path, audio, encoder, normalize):
    command = build_encode_command(tmp_path / "input.mkv", tmp_path / "out.mkv",
                                   VideoParameters(("setfield=prog",), ""), audio=audio)
    assert ("0:a:0" in command) == (encoder is not None)
    assert command[command.index("-abort_on") + 1] == "empty_output_stream"
    assert ("-copyinkf:a" in command) == (encoder == "copy")
    assert ("-af" in command) == normalize
    assert ("-ac:a" in command) == normalize
    if encoder:
        assert command[command.index("-c:a") + 1] == encoder
    if audio.result == "near_mono":
        assert command[command.index("-af") + 1].startswith("pan=mono|c0=c0,loudnorm=")
    if audio.result in ("one_active_channel", "mono_with_bleed"):
        assert command[command.index("-af") + 1].startswith("pan=mono|c0=c1,loudnorm=")
