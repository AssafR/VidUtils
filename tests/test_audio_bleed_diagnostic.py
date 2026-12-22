import numpy as np
from scipy.signal import butter, sosfiltfilt

from vidutils.audio.audio_bleed_diagnostic import compare_bleed_models


def stereo_fixture(*, shared):
    """Reproduce fixed-offset, muffled bleed and an unrelated quiet channel."""
    rng = np.random.default_rng(1307)
    rate = 16000
    lowpass = butter(2, 2000, fs=rate, output="sos")
    windows = []
    for index in range(8):
        loud = rng.normal(0, .15, rate)
        quiet = (.14 * np.roll(sosfiltfilt(lowpass, loud), 2 + index % 3)
                 + rng.normal(0, .002, rate) if shared else rng.normal(0, .014, rate))
        windows.append((rate, np.stack((quiet, loud))))
    return windows


def test_muffling_model_recovers_shared_audio_on_held_out_windows():
    result = compare_bleed_models(stereo_fixture(shared=True), dominant=1)
    assert result.train_windows == result.held_out_windows == 4
    assert result.muffled_error < .25
    assert result.muffled_error < result.gain_only_error / 2
    assert result.improved_windows == 4


def test_muffling_model_cannot_explain_independent_quiet_audio():
    result = compare_bleed_models(stereo_fixture(shared=False), dominant=1)
    assert result.muffled_error > .95
