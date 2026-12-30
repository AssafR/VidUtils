from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest

from vidutils.vhs import mixed_video


def capture(path, runs, rate=Fraction(25), audio=True, audio_delay=0, *, b_frames=False):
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
            codec.options = ({"bframes": "3", "sc_threshold": "0"} if b_frames
                             else {"crf": "0", "preset": "ultrafast"})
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


def video_payloads(path):
    with av.open(str(path)) as media:
        return [bytes(p) for p in media.demux(video=0) if p.size]


def test_video_packets_remain_identical_in_decode_order(tmp_path):
    source = tmp_path / "bframes.mkv"
    capture(source, [(128, 96, 47), (128, 64, 42)], b_frames=True)
    with av.open(str(source)) as media:
        times = [p.pts for p in media.demux(video=0) if p.size]
        assert times != sorted(times)
    original = video_payloads(source)
    for run in mixed_video.split(source)["segments"]:
        with av.open(run.path) as media:
            assert media.streams.video[0].codec_context.name == "h264"
            assert len(list(media.decode(video=0))) == run.frames
        assert video_payloads(run.path) == original[run.start:run.end]


@pytest.mark.parametrize("later_key", [False, True])
def test_missing_keyframe_never_falls_back_to_encoding(tmp_path, monkeypatch, later_key, capsys):
    source = tmp_path / "missing.mkv"
    runs = [(128, 96, 5), (128, 64, 4)]
    if later_key:
        runs.append((128, 64, 7))
    runs.append((128, 96, 3))
    capture(source, runs)
    original = video_payloads(source)
    decode = mixed_video.iter_decoded_frames

    def lose_key(container, stream, **options):
        for i, frame in enumerate(decode(container, stream, **options)):
            if stream.type != "video" or i != 5:
                yield frame

    monkeypatch.setattr(mixed_video, "iter_decoded_frames", lose_key)
    plan = mixed_video.scan(source)
    report = mixed_video.split(source, progress=True)
    final = capsys.readouterr().err.strip().split("\r")[-1]
    assert f"V copied={sum(s.video_packets for s in report['segments'])} dropped=3" in final
    # Four complete 1024-sample packets fit between 240 ms and 360 ms.
    assert "dropped=4 repeated=0" in final
    mixed_video.verify_plan(plan, report)
    first, middle, last = report["segments"]
    assert middle.skipped_frames == 3
    assert video_payloads(first.path) == original[:5]
    assert video_payloads(last.path) == original[-3:]
    if later_key:
        assert video_payloads(middle.path) == original[9:16]
        assert middle.copy_start_seconds == pytest.approx(.36)
        with av.open(middle.path) as result:
            assert next(result.decode(audio=0)).to_ndarray()[0, 0] == 9 * 1920
    else:
        assert not middle.written and not Path(middle.path).exists()


def test_short_first_interval_does_not_set_the_segment_rate(tmp_path):
    # Opening PTS of the 480-line run on Tape 29, in its 90 kHz source clock.
    pts = [0, 153, 3156, 6159, 9162, 12165]
    clock = Fraction(1, 90000)
    path = tmp_path / "switch.mkv"
    with av.open(str(path), "w") as mux:
        stream = mux.add_stream("ffv1", rate=Fraction(30000, 1001))
        stream.codec_context.width, stream.codec_context.height = 96, 64
        stream.codec_context.pix_fmt = "yuv420p"
        stream.codec_context.time_base = clock
        for timestamp in pts:
            frame = av.VideoFrame.from_ndarray(np.full((96, 96), 128, np.uint8), format="yuv420p")
            frame.time_base = clock
            frame.pts = timestamp
            for packet in stream.encode(frame):
                mux.mux(packet)
        for packet in stream.encode(None):
            mux.mux(packet)
    part, = mixed_video.split(path)["segments"]
    with av.open(part.path) as result:
        assert part.nominal_rate == "30000/1001"
        assert result.streams.video[0].codec_context.name == "ffv1"
        assert [f.pts for f in result.decode(video=0)] == [0, 2, 35, 68, 102, 135]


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
    preview = capsys.readouterr()
    assert "[0, 5)" in preview.out
    assert "Scanning" in preview.err and "ETA" in preview.err
    assert "9 frames, 128x64" in preview.err
    assert "V planned=9 dropped=0 errors=0" in preview.err
    assert "A copied" not in preview.err
    assert "segments=1" in preview.err and "segments=2" in preview.err
    assert main([*args, "--dry-run", "--no-progress"]) == 0
    assert "Scanning" not in capsys.readouterr().err
    parts = json.loads(report.read_text(encoding="utf-8"))["segments"]
    assert not any(Path(part["path"]).exists() for part in parts)
    assert main(args) == 0
    progress = capsys.readouterr().err
    assert "Splitting" in progress and "segments=2" in progress
    assert "V copied=9 dropped=0 errors=0" in progress
    for part in parts:
        with av.open(part["path"]) as media:
            samples = np.concatenate([frame.to_ndarray().reshape(-1, 2) for frame in media.decode(audio=0)])
            assert samples[0, 0] == part["start"] * 1920
            assert len(samples) == part["frames"] * 1920
    assert main(args) == 2
    assert main([*args, "--report", str(source)]) == 2


@pytest.mark.parametrize("frames,duration,has_eta", [(2, None, True), (0, None, False), (0, 1, False)])
def test_progress_with_missing_or_short_duration(frames, duration, has_eta, capsys):
    container = SimpleNamespace(duration=duration)
    video = SimpleNamespace(duration=None, frames=frames)
    run = mixed_video.Segment("part.mkv", 0, 720, 480)
    report = {"segments": [run], "decode_errors": 0}
    with mixed_video._progress(container, video, False, report, None) as advance:
        advance(run, Fraction(1, 5))
        advance(run, Fraction(2, 5))
    final = capsys.readouterr().err.strip().split("\r")[-1]
    assert "2 frames, 720x480" in final
    assert ("ETA" in final) == has_eta


def test_progress_counts_switches_even_when_a_size_returns(tmp_path, capsys):
    source = tmp_path / "switch.mkv"
    capture(source, [(128, 96, 1), (128, 64, 2), (128, 96, 1)], audio=False)
    mixed_video.split(source, progress=True)
    progress = capsys.readouterr().err
    assert "4 frames, 128x96, segments=3" in progress
    assert "A copied" not in progress


def test_progress_keeps_audio_counts_in_a_narrow_terminal(tmp_path, monkeypatch, capsys):
    source = tmp_path / "short.mkv"
    capture(source, [(128, 96, 2)])
    tqdm = mixed_video.tqdm

    def narrow_bar(**options):
        return tqdm(**dict(options, dynamic_ncols=False, ncols=120))

    monkeypatch.setattr(mixed_video, "tqdm", narrow_bar)
    mixed_video.split(source, progress=True)
    final = capsys.readouterr().err.strip().split("\r")[-1]
    assert "V c=2 d=0 e=0 A c=5 d=0 r=0" in final


def test_invalid_audio_packets_fill_the_gap_across_a_cut(tmp_path, monkeypatch):
    source = tmp_path / "dropout.mkv"
    capture(source, [(128, 96, 1), (128, 64, 4)])
    decode = mixed_video.iter_decoded_frames

    def damaged():
        raise av.error.InvalidDataError(1, "bad AAC packet")

    def decode_with_damage(container, stream, *, on_error, on_packet=None):
        if stream.type != "audio":
            return decode(container, stream, on_error=on_error, on_packet=on_packet)
        packets = list(container.demux(stream))
        for i in (1, 2):
            packets[i] = SimpleNamespace(pts=packets[i].pts, size=0, decode=damaged)
        return decode(SimpleNamespace(demux=lambda _: packets), stream, on_error=on_error, on_packet=on_packet)

    monkeypatch.setattr(mixed_video, "iter_decoded_frames", decode_with_damage)
    report = mixed_video.split(source)
    assert report["complete"] and report["audio_decode_errors"] == 2
    assert "bad AAC packet" in report["first_audio_error"]
    opening, rest = report["segments"]
    # Missing samples [1024, 3072) straddle the cut at 40 ms (sample 1920).
    assert (opening.silence_samples, rest.silence_samples) == (896, 1152)
    for run in (opening, rest):
        assert run.silence_seconds == pytest.approx(run.silence_samples / 48000)
        assert run.measured_audio_offset == 0
        assert abs(run.measured_end_difference) <= .0011
        with av.open(run.path) as media:
            pcm = np.concatenate([f.to_ndarray().reshape(-1, 2) for f in media.decode(audio=0)])
        expected = np.arange(run.start * 1920, run.end * 1920)
        expected[(expected >= 1024) & (expected < 3072)] = 0
        np.testing.assert_array_equal(pcm, np.repeat(expected[:, None], 2, axis=1))


def mp2_capture(path, *, gap=None, runs=None):
    """Pair unique MP2 frames with two H.264 runs on a millisecond clock."""
    video = path.with_suffix(".video.mkv")
    capture(video, runs or [(128, 96, 8), (128, 64, 10)], audio=False)
    with av.open(str(video)) as source, av.open(str(path), "w") as mux:
        track = mux.add_stream_from_template(source.streams.video[0], opaque=True)
        sound = mux.add_stream("mp2", rate=48000, layout="stereo")
        sound.codec_context.bit_rate = 128000
        for packet in source.demux(video=0):
            if packet.size:
                packet.stream = track
                mux.mux(packet)
        for i in range(30):
            values = np.arange(1152) * (16 + i) / 48000
            wave = np.round(12000 * np.sin(values * 2 * np.pi * 40)).astype(np.int16)
            frame = av.AudioFrame.from_ndarray(np.repeat(wave, 2)[None, :], layout="stereo")
            frame.sample_rate = 48000
            frame.time_base = Fraction(1, 48000)
            frame.pts = i * 1152
            for packet in sound.encode(frame):
                packet.pts = packet.dts = i * 1152
                if i != gap:
                    mux.mux(packet)
        for packet in sound.encode(None):
            mux.mux(packet)


def test_mp4_with_layer_two_audio_writes_mp2_without_reencoding(tmp_path):
    source = tmp_path / "capture.mp4"
    mp2_capture(source, runs=[(128, 96, 18)])
    with av.open(str(source)) as media:
        original = [bytes(packet) for packet in media.demux(audio=0) if packet.size]
    part, = mixed_video.split(source)["segments"]
    assert part.written and part.audio_codec == "mp2"
    assert audio_payloads(part.path) == original
    with av.open(part.path) as media:
        assert sum(frame.samples for frame in media.decode(audio=0)) == len(original) * 1152


def audio_payloads(path):
    with av.open(str(path)) as media:
        assert media.streams.audio[0].codec_context.name == "mp2"
        return [bytes(packet) for packet in media.demux(audio=0) if packet.size]


@pytest.mark.parametrize("gap", [None, 13])
def test_mp2_stream_copy_keeps_payloads_and_cut_clock(tmp_path, gap, capsys):
    source = tmp_path / "audio.mkv"
    mp2_capture(source, gap=gap)
    expected = audio_payloads(source)
    if gap is not None:
        expected.insert(gap, expected[gap - 1])
    first, rest = mixed_video.split(source, progress=True)["segments"]
    repeated = int(gap is not None)
    assert f"A copied={30 - repeated} dropped=0 repeated={repeated}" in capsys.readouterr().err
    # At 320 ms the packet starting at 312 ms straddles the resolution cut.
    assert audio_payloads(first.path) == expected[:14]
    assert audio_payloads(rest.path) == expected[14:]
    assert rest.measured_audio_offset == pytest.approx(.016, abs=.001)
    assert first.repeated_audio_packets == int(gap is not None)
    assert not rest.repeated_audio_packets
    for run in (first, rest):
        with av.open(run.path) as media:
            packets = [p for p in media.demux(audio=0) if p.size]
            assert len(packets) == run.audio_packets and all(p.is_keyframe for p in packets)
        with av.open(run.path) as media:
            assert sum(f.samples for f in media.decode(audio=0)) == run.audio_packets * 1152


def test_continuous_mp2_clock_drift_does_not_end_audio(tmp_path, monkeypatch):
    source = tmp_path / "drift.mkv"
    mp2_capture(source, runs=[(128, 96, 18)])
    decode = mixed_video.iter_decoded_frames

    def drifting(container, stream, **kwargs):
        for i, frame in enumerate(decode(container, stream, **kwargs)):
            if stream.type == "audio":
                # Each packet is only 0.125 ms early, but after nine packets
                # the offset from a fixed sample grid exceeds one millisecond.
                frame.time_base = Fraction(1, 48000)
                frame.pts = 1146 * i
            yield frame

    monkeypatch.setattr(mixed_video, "iter_decoded_frames", drifting)
    result = mixed_video.split(source)
    run, = result["segments"]
    assert result["audio_decode_errors"] == 0
    assert run.unresolved_audio_start is None
    assert run.repeated_audio_packets == 0
    assert audio_payloads(run.path) == audio_payloads(source)


def test_delayed_audio_retains_source_offset(tmp_path):
    source = tmp_path / "late.mkv"
    capture(source, [(96, 64, 10), (96, 48, 10)], audio_delay=4800)
    opening, rest = mixed_video.split(source)["segments"]
    assert opening.measured_audio_offset == pytest.approx(.1, abs=.001)
    assert opening.audio_samples == 14400
    assert "Audio starts 100 ms after video" in opening.warnings
    assert rest.measured_audio_offset == 0
    assert rest.audio_samples == 19200


def test_video_warnings_locate_damage_in_second_part(tmp_path, monkeypatch):
    source = tmp_path / "tail.mkv"
    capture(source, [(128, 96, 10), (128, 64, 15)], audio=False)
    original = mixed_video._pictures

    def damaged(frames):
        for index, (frame, start, stop, estimated) in enumerate(original(frames)):
            if index in (12, 13, 23):
                frame = SimpleNamespace(pts=frame.pts, time_base=frame.time_base, opaque=frame.opaque,
                                        width=frame.width, height=frame.height, interlaced_frame=False,
                                        is_corrupt=True, key_frame=False)
            yield frame, start, stop, estimated

    monkeypatch.setattr(mixed_video, "_pictures", damaged)
    for operation in (mixed_video.scan, mixed_video.split):
        first, second = operation(source)["segments"]
        assert not first.issues
        assert second.corrupt == 3
        assert "Corrupt video at frames 12–13 (part 00:00:00.080–00:00:00.120)" in second.warnings
        assert "Corrupt video at frame 23 (part 00:00:00.520)" in second.warnings
        assert "Estimated video timing at frame 24 (part 00:00:00.560)" in second.warnings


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
    assert cli.main(args) == 2
    assert cli.main([*args, "--overwrite"]) == 0
    assert all(file.is_file() for file in tmp_path.iterdir())


@pytest.mark.parametrize("trim_first", [False, True])
def test_combined_damage_publishes_matching_parts(tmp_path, monkeypatch, capsys, trim_first):
    import shutil
    from vidutils.cli import trim_padding as cli, vhs_segment
    from vidutils.trimming import trim_padding

    source = tmp_path / "damage.mkv"
    capture(source, [(128, 96, 5), (128, 64, 14)])
    decode = mixed_video.iter_decoded_frames

    def with_damage(container, stream, *, on_error, on_packet=None):
        for i, frame in enumerate(decode(container, stream, on_error=on_error, on_packet=on_packet)):
            # Lose the last picture of the first size and audio across the cut.
            if (stream.type == "video" and i == 4) or (stream.type == "audio" and i in (10, 11)):
                on_error(frame.pts, f"damaged {stream.type}")
                continue
            yield frame

    monkeypatch.setattr(mixed_video, "iter_decoded_frames", with_damage)
    if trim_first:
        if not shutil.which("ffmpeg"):
            pytest.skip("Requires FFmpeg")
        monkeypatch.setattr(trim_padding, "find_content_range", lambda *args: (0, 0., .4))
        monkeypatch.setattr(trim_padding, "find_keyframe_bounds", lambda *args: (0., None))
        monkeypatch.setattr(trim_padding, "describe_removed_areas", lambda *args: "No padding")
        status = cli.main([str(source), "-o", str(tmp_path / "part.mkv"), "--split-on-resolution-change"])
    else:
        status = vhs_segment.main([str(source), "--prefix", "part"])
    assert status == 1
    messages = capsys.readouterr()
    if not trim_first:
        assert "V copied=18 dropped=0 errors=1" in messages.err
        assert "dropped=2 repeated=0 silence=2,048 samples" in messages.err
    assert "1 video decode errors" in messages.err
    assert "2 audio decode errors" in messages.err
    assert "source clock 00:00:00.160" in messages.err
    assert "Review cuts around frames" not in messages.err
    assert "silence" in messages.err
    parts = sorted(tmp_path.glob("part_*.mkv"))
    assert len(parts) == 2
    for path, count in zip(parts, [4, 14], strict=True):
        assert str(path) in messages.out
        with av.open(str(path)) as media:
            assert len(list(media.decode(video=0))) == count
    assert not (tmp_path / "part.mkv").exists()


def test_audio_reset_keeps_video_without_inventing_duration(tmp_path, monkeypatch):
    source = tmp_path / "reset.mkv"
    capture(source, [(96, 64, 5), (96, 48, 6)])
    decode = mixed_video.iter_decoded_frames

    def with_reset(container, stream, *, on_error, on_packet=None):
        for index, frame in enumerate(decode(container, stream, on_error=on_error, on_packet=on_packet)):
            if stream.type == "audio" and index == 3:
                frame.pts = 0
            yield frame

    monkeypatch.setattr(mixed_video, "iter_decoded_frames", with_reset)
    result = mixed_video.split(source)
    assert result["audio_decode_errors"] == 1
    opening, rest = result["segments"]
    assert opening.audio_samples == 3072
    assert rest.audio_samples == 0
    for part in [opening, rest]:
        assert part.written and part.unresolved_audio_start is not None
        assert part.silence_samples == 0
        with av.open(part.path) as media:
            assert len(list(media.decode(video=0))) == part.frames


@pytest.mark.parametrize("mixed", [False, True])
def test_damage_only_in_trim_scan_is_reported(tmp_path, monkeypatch, capsys, mixed):
    from vidutils.cli.vhs_segment import report_segments
    from vidutils.trimming import trim_padding

    staged = tmp_path / "staged.mkv"
    runs = [(96, 64, 10)]
    if mixed:
        runs.append((96, 48, 10))
    capture(staged, runs)
    scan = mixed_video.scan

    def damaged_scan(*args, **kwargs):
        result = scan(*args, **kwargs)
        result["decode_errors"] = 1
        result["first_error"] = "scan-only error"
        result["segments"][0].corrupt = 1
        return result

    monkeypatch.setattr(mixed_video, "scan", damaged_scan)
    output = tmp_path / "out.mkv"
    result = trim_padding.publish_trimmed(staged, output, overwrite=False, source=tmp_path / "original.mkv")
    assert report_segments(result) == 1
    assert "scan-only error" in capsys.readouterr().err
    assert result["segments"][0].corrupt == 1
    assert all(Path(r.path).is_file() for r in result["segments"])
    assert output.exists() == (not mixed)


def test_cut_mismatch_still_rejects_publication(tmp_path, monkeypatch):
    from vidutils.trimming import trim_padding

    staged = tmp_path / "staging" / "trim.mkv"
    staged.parent.mkdir()
    capture(staged, [(96, 64, 5), (96, 48, 6)])
    split = mixed_video.split

    def inconsistent(*args, **kwargs):
        result = split(*args, **kwargs)
        result["segments"][0].end += 1
        return result

    monkeypatch.setattr(mixed_video, "split", inconsistent)
    with pytest.raises(ValueError, match="boundaries changed"):
        trim_padding.publish_trimmed(staged, tmp_path / "out.mkv", overwrite=False, source=tmp_path / "source.mkv")
    assert not list(tmp_path.glob("out*.mkv"))


@pytest.mark.parametrize("code", [-1094995529, 3199971767, 183, 1])
def test_trim_retry_never_encodes_video(tmp_path, code, monkeypatch):
    from vidutils.trimming import trim_padding
    source = tmp_path / "input.ts"
    target = tmp_path / "out.mkv"
    staged = tmp_path / "private.mkv"
    command = trim_padding.build_ffmpeg_command(source, target, 0., 0., None, False)
    commands = []

    def execute(argv):
        commands.append(argv)
        return code if len(commands) == 1 else 0

    monkeypatch.setattr(trim_padding, "_run_ffmpeg", execute)
    result, retry = trim_padding.stage_trim(command, staged)
    assert retry == (code != 1)
    assert result == (0 if retry else 1)
    assert len(commands) == 1 + retry
    for argv in commands:
        assert argv[-1] == str(staged)
        assert argv[argv.index("-c") + 1] == "copy"
        assert "-c:v" not in argv
    if retry:
        assert commands[1][commands[1].index("-fflags") + 1] == "+genpts+discardcorrupt"
        assert "-c:a:0" not in commands[1]
