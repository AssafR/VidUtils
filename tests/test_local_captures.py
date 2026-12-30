"""Opt-in regression checks against the original cassette captures."""

import os
from pathlib import Path

import av
import pytest

from vidutils.audio.audio_channel_analysis import analyze_audio
from vidutils.vhs import mixed_video
from vidutils.vhs.pal_cadence_probe import presentation_fps


@pytest.fixture(scope="module")
def captures():
    directory = os.environ.get("VIDUTILS_CAPTURE_DIR")
    if not directory:
        pytest.skip("Set VIDUTILS_CAPTURE_DIR to run the local cassette tests")
    return Path(directory)


def capture_file(directory, pattern):
    # Identify captures by timestamp so customer names can be removed.
    matches = list(directory.glob(pattern))
    assert len(matches) == 1, f"Expected one {pattern} in {directory}, found {len(matches)}"
    return matches[0]


def split_opening(source, tmp_path):
    # Keep whole TS packets. The demuxer can still encounter a partial final frame.
    clip = tmp_path / "opening.ts"
    with source.open("rb") as stream:
        clip.write_bytes(stream.read(90_000 * 188))
    plan = mixed_video.scan(clip)
    assert not list(tmp_path.glob("*.mkv"))
    result = mixed_video.split(clip)
    mixed_video.verify_plan(plan, result)
    return result


def test_cassette_29_audio_damage_across_pal_ntsc_switch(captures, tmp_path):
    result = split_opening(capture_file(captures, "*_20240814_15201640.ts"), tmp_path)
    assert result["audio_decode_errors"] == 3
    pal, ntsc = result["segments"]
    assert (pal.width, pal.height, pal.nominal_rate) == (720, 576, "25")
    assert (ntsc.width, ntsc.height, ntsc.nominal_rate) == (720, 480, "30000/1001")
    for part in (pal, ntsc):
        assert part.written and part.video_codec == "h264" and part.audio_codec == "aac"
        assert part.repeated_audio_packets > 0
        assert part.audio_packets > part.repeated_audio_packets


def test_cassette_05_pal_review_plan(captures, capsys):
    from vidutils.cli.vhs_review import main

    source = capture_file(captures, "* 05 - *Bar Mitzvah.mp4")
    assert main(["--non-interactive", "--dry-run", "--cq", "27", "--aspect", "4:3",
                 "--mod", "8", "--snap-size", "--mkv", "--265", "--treatment", "deinterlace",
                 str(source)]) == 0
    plan = capsys.readouterr().out
    assert "50p from 25.000 interlaced frames/s" in plan
    assert "_CUSTOMER_50p.mkv" in plan
    assert '"-fps_mode:v" "passthrough"' in plan
    assert '"-enc_time_base:v" "filter"' in plan


def test_cassette_05_mp4_copies_all_layer_two_packets(captures, tmp_path):
    source = capture_file(captures, "* 05 - *Bar Mitzvah.mp4")
    part, = mixed_video.split(source, output_dir=tmp_path)["segments"]
    assert part.written and part.frames == 27_733
    assert part.audio_codec == "mp2" and part.audio_packets == 46_222
    with av.open(str(source)) as original, av.open(part.path) as result:
        assert result.streams.audio[0].codec_context.codec.canonical_name == "mp2"
        before = (bytes(packet) for packet in original.demux(audio=0) if packet.size)
        after = (bytes(packet) for packet in result.demux(audio=0) if packet.size)
        for index, (left, right) in enumerate(zip(before, after, strict=True)):
            assert left == right, f"Audio packet {index} changed"


def test_cassette_34_ntsc_keeps_both_audio_channels(captures):
    source = capture_file(captures, "* 34 NTSC_001_720x480_NTSC.mkv")
    analysis = analyze_audio(source)
    assert analysis.checked_windows >= 8
    assert analysis.result == "separate"
    assert analysis.action == "copy"


def test_cassette_34_ntsc_split_preserves_aac_access_points(captures, tmp_path, monkeypatch):
    from itertools import islice

    source = capture_file(captures, "* 34 NTSC.mkv")
    decode = mixed_video.iter_decoded_frames

    def opening(container, stream, **kwargs):
        frames = decode(container, stream, **kwargs)
        return islice(frames, 240) if stream.type == "video" else frames

    monkeypatch.setattr(mixed_video, "iter_decoded_frames", opening)
    part, = mixed_video.split(source, output_dir=tmp_path)["segments"]
    with av.open(part.path) as result:
        audio = result.streams.audio[0]
        assert audio.codec_context.name == "aac"
        packets = [packet for packet in result.demux(audio) if packet.size]
        assert len(packets) == part.audio_packets > 300
        assert all(packet.is_keyframe for packet in packets)


def test_cassette_34_damage_is_confined_to_the_tail(captures):
    report = mixed_video.scan(capture_file(captures, "*_20240812_19202100.ts"))
    part, = report["segments"]
    assert part.frames == 120681 and part.corrupt == 1
    assert "Corrupt video at frame 120679 (part 01:20:27.143)" in part.warnings
    assert "Estimated video timing at frame 120680 (part 01:20:27.223)" in part.warnings
    assert not any("[0, 120681)" in message for message in part.warnings)


def audio_payloads(path):
    with av.open(str(path)) as media:
        assert media.streams.audio[0].codec_context.name == "mp2"
        return [bytes(packet) for packet in media.demux(audio=0) if packet.size]


def test_cassette_34_preserves_mp2_audio(captures, tmp_path):
    result = split_opening(capture_file(captures, "*_20240812_19202100.ts"), tmp_path)
    part, = result["segments"]
    assert (part.width, part.height, part.video_codec) == (720, 576, "mpeg2video")
    original = audio_payloads(tmp_path / "opening.ts")
    assert len(original) == 883
    assert audio_payloads(part.path) == original


@pytest.mark.parametrize("suffix,expected", [("005_720x576_PAL", 25), ("006_720x480_NTSC", 30000 / 1001)])
def test_cassette_28_playback_rate(captures, suffix, expected):
    path = capture_file(captures, f"*_20240813_20102200_{suffix}.mkv")
    with av.open(str(path)) as media:
        nominal = float(media.streams.video[0].average_rate)
    assert presentation_fps(path, nominal) == pytest.approx(expected)
