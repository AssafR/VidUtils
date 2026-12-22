from fractions import Fraction
from types import SimpleNamespace

import numpy as np

from vidutils.core.video_sampling import read_video_window


def test_seek_retries_incomplete_window_and_keeps_target_timestamp():
    time_base = Fraction(1, 25)
    stream = SimpleNamespace(time_base=time_base, start_time=100, average_rate=25)
    seeks = []

    def packet(pts):
        frame = SimpleNamespace(pts=pts, time_base=time_base, is_corrupt=False,
                                to_ndarray=lambda **_: np.zeros((2, 2, 3), np.uint8))
        return SimpleNamespace(dts=pts, time_base=time_base, decode=lambda: [frame])

    def seek(pts, **options):
        assert options == {"backward": True, "any_frame": False, "stream": stream}
        seeks.append(pts)

    def demux(_):
        return map(packet, (249, 250) if len(seeks) == 1 else (248, 249, 250, 251))

    samples = read_video_window(SimpleNamespace(seek=seek, demux=demux), stream, 6, 2)

    assert seeks == [200, 125]
    assert [(sample.pts, sample.seconds) for sample in samples] == [(250, 6), (251, 6.04)]
