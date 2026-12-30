from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest

from vidutils.vhs import mixed_video


def capture(path, runs, rate=Fraction(25), audio=True, audio_delay=0):
    """Mux independent H.264 sequences with new SPS into one changing video stream."""
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=rate)
        stream.codec_context.width, stream.codec_context.height = runs[0][:2]
        stream.time_base = 1 / rate
        if audio:
            sound = output.add_stream("pcm_s16le", rate=48000, layout="stereo")
        index = 0
        for width, height, count in runs:
            codec = av.CodecContext.create("libx264", "w")
            codec.width, codec.height = width, height
            codec.pix_fmt = "yuv420p"
            codec.time_base = 1 / rate
            codec.options = {"crf": "0", "preset": "ultrafast"}
            for i in range(count + 1):
                frame = None
                if i < count:
                    data = np.full((height * 3 // 2, width), 128, dtype=np.uint8)
                    data[:height] = index + 20
                    frame = av.VideoFrame.from_ndarray(data, format="yuv420p")
                    frame.pts = index
                    index += 1
                for packet in codec.encode(frame):
                    packet.stream = stream
                    output.mux(packet)
        if audio:
            samples = round(index * 48000 / rate)
            for start in range(0, samples, 1024):
                values = np.arange(start, min(samples, start + 1024)).astype(np.int16)
                block = av.AudioFrame.from_ndarray(np.repeat(values, 2)[None, :], layout="stereo")
                block.sample_rate = 48000
                block.time_base = Fraction(1, 48000)
                block.pts = start + audio_delay
                for packet in sound.encode(block):
                    output.mux(packet)


@pytest.mark.parametrize("runs,rate", [
    ([(720, 576, 12)], Fraction(25)),
    ([(720, 480, 12)], Fraction(30000, 1001)),
    ([(720, 576, 9), (720, 480, 15)], Fraction(30000, 1001)),
    ([(720, 576, 5), (720, 480, 12), (720, 576, 1), (640, 576, 2)], Fraction(25)),
])
def test_split(tmp_path, runs, rate):
    source = tmp_path / "Tape (שלום) 28.mkv"
    capture(source, runs, rate)
    parts = tmp_path / "new parts"
    plan = mixed_video.scan(source, output_dir=parts)
    assert not parts.exists()
    assert [r.frames for r in plan["segments"]] == [n for _, _, n in runs]
    result = mixed_video.split(source, output_dir=parts)
    assert result["complete"] and not result["decode_errors"]
    index = 0
    for number, (r, (w, h, count)) in enumerate(zip(result["segments"], runs, strict=True), 1):
        assert (r.start, r.end) == (index, index + count)
        suffix = {576: "_PAL", 480: "_NTSC"}.get(h, "") if w == 720 else ""
        assert Path(r.path).name == f"{source.stem}_{number:03d}_{w}x{h}{suffix}.mkv"
        with av.open(r.path) as media:
            frames = list(media.decode(video=0))
            assert [(f.width, f.height) for f in frames] == [(w, h)] * count
            assert [bytes(f.planes[0])[0] for f in frames] == list(range(20 + index, 20 + index + count))
            assert frames[0].pts == 0
        with av.open(r.path) as media:
            audio = list(media.decode(audio=0))
            assert abs(sum(f.samples for f in audio) - count * 48000 / rate) < 100
            assert len(audio[0].layout.channels) == 2
        index += count
    with pytest.raises(FileExistsError):
        mixed_video.split(source, output_dir=parts)


def test_unreliable_clock():
    frames = [SimpleNamespace(pts=t, time_base=Fraction(1, 1000)) for t in [133, 173, 173, None, 100, 700]]
    pictures = list(mixed_video._pictures(frames))
    assert [round(start * 1000) for _, start, _, _ in pictures] == [133, 173, 305, 436, 568, 700]
    assert [estimated for *_, estimated in pictures] == [False, True, True, True, True, True]


def test_duplicate_pts_at_short_opening():
    frames = [SimpleNamespace(pts=t, time_base=Fraction(1, 1000))
              for t in [33, 100, 100, 233, 233, 233, 233, 300, 300, 333, 433]]
    pictures = list(mixed_video._pictures(frames))
    assert pictures[8][2] == pictures[9][1] == Fraction(333, 1000)
    assert all(start < stop for _, start, stop, _ in pictures)


def test_failed_mux_is_not_published(tmp_path, monkeypatch):
    source = tmp_path / "original.mkv"
    capture(source, [(96, 64, 3)], audio=False)

    def fail(*args):
        raise ValueError("Bad mux")

    monkeypatch.setattr(mixed_video, "_verify", fail)
    with pytest.raises(ValueError, match="Bad mux"):
        mixed_video.split(source)
    assert list(tmp_path.iterdir()) == [source]


def test_cli_and_audio_boundaries(tmp_path, capsys):
    import json
    from vidutils.cli.vhs_segment import main

    source = tmp_path / "a (1).mkv"
    capture(source, [(128, 96, 5), (128, 64, 4)])
    report = tmp_path / "plan.json"
    args = [str(source), "--prefix", "copy"]
    assert main([*args, "--dry-run", "--report", str(report)]) == 0
    assert "[0, 5)" in capsys.readouterr().out
    parts = json.loads(report.read_text(encoding="utf-8"))["segments"]
    assert not any(Path(part["path"]).exists() for part in parts)
    assert main(args) == 0
    for part in parts:
        with av.open(part["path"]) as media:
            samples = np.concatenate([frame.to_ndarray().reshape(-1, 2) for frame in media.decode(audio=0)])
            assert samples[0, 0] >> 16 == part["start"] * 1920
            assert len(samples) == part["frames"] * 1920
    assert main(args) == 2
    assert main([*args, "--report", str(source)]) == 2


def test_delayed_audio_retains_source_offset(tmp_path):
    source = tmp_path / "late.mkv"
    capture(source, [(96, 64, 10), (96, 48, 10)], audio_delay=4800)
    opening, rest = mixed_video.split(source)["segments"]
    assert opening.measured_audio_offset == pytest.approx(.1, abs=.001)
    assert opening.audio_samples == 14400
    assert opening.warnings
    assert rest.measured_audio_offset == 0
    assert rest.audio_samples == 19200


def test_decode_damage_retains_returned_frames():
    from vidutils.core.video_sampling import iter_video_frames

    def broken():
        raise av.error.InvalidDataError(1, "bad packet")

    packets = [
        SimpleNamespace(pts=0, decode=lambda: [1]),
        SimpleNamespace(pts=10, decode=broken),
        SimpleNamespace(pts=None, decode=lambda: [2, 3]),
    ]
    errors = []
    container = SimpleNamespace(demux=lambda stream: packets)
    frames = iter_video_frames(container, None, on_error=lambda pts, exc: errors.append(pts))
    assert list(frames) == [1, 2, 3]
    assert errors == [10]


@pytest.mark.parametrize("runs,opening", [
    ([(128, 96, 14)], 0),
    ([(720, 576, 5), (720, 480, 14)], 5),
    ([(720, 576, 5), (720, 480, 9), (720, 576, 2)], 0),
])
def test_trim_resolution_changes(tmp_path, runs, opening, monkeypatch):
    import shutil
    from vidutils.cli import trim_padding as cli
    from vidutils.trimming import trim_padding

    if not shutil.which("ffmpeg"):
        pytest.skip("Requires FFmpeg for the stream-copy trim")
    source = tmp_path / "Tape (28).mkv"
    capture(source, runs)
    # Isolate classification while exercising the real trim, coverage check and split.
    start = opening / 25
    monkeypatch.setattr(trim_padding, "find_content_range", lambda *args: (opening, start, start + .4))
    monkeypatch.setattr(trim_padding, "find_keyframe_bounds", lambda *args: (start, None))
    monkeypatch.setattr(trim_padding, "describe_removed_areas", lambda *args: "No padding")
    target = tmp_path / "edited.mkv"
    args = [str(source), "-o", str(target), "--split-on-resolution-change",
            "--min-removable-streak-seconds", "0"]
    assert cli.main([*args, "--dry-run"]) == 0
    assert list(tmp_path.iterdir()) == [source]
    assert cli.main(args) == 0
    if len(runs) == 1 or opening:
        with av.open(str(target)) as container:
            assert container.streams.video[0].codec_context.name == "h264"
            assert container.streams.audio[0].codec_context.name == "pcm_s16le"
            width, height, count = runs[-1]
            assert [(f.width, f.height) for f in container.decode(video=0)] == [(width, height)] * count
        assert not list(tmp_path.glob("edited_*.mkv"))
    else:
        assert not target.exists()
        parts = sorted(tmp_path.glob("edited_*.mkv"))
        assert [part.name for part in parts] == [
            "edited_001_720x576_PAL.mkv", "edited_002_720x480_NTSC.mkv",
            "edited_003_720x576_PAL.mkv"]
        for part, (width, height, count) in zip(parts, runs, strict=True):
            with av.open(str(part)) as container:
                assert [(f.width, f.height) for f in container.decode(video=0)] == [(width, height)] * count
    assert cli.main(args) == 1
    assert cli.main([*args, "--overwrite"]) == 0
    assert all(file.is_file() for file in tmp_path.iterdir())
