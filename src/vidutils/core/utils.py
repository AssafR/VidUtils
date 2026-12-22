import bisect
import cv2
import numpy as np
from scipy.stats import entropy as scipy_entropy
import sys
from vidutils.core.vidfile_iterator import FileFrameIterator
from tqdm import tqdm
from datetime import timedelta
from collections import OrderedDict

RESIZE_DIM_FOR_MSE = (64, 64)  # Resize dimensions for MSE calculation


def snap_range_to_keyframes(
    start_s: float,
    end_s: float,
    keyframes: list[float],
    *,
    video_duration_s: float | None = None,
    end_strict: bool = False,
) -> tuple[float, float | None]:
    """Expand a time range to surrounding keyframe boundaries."""
    if not keyframes:
        raise ValueError("at least one keyframe is required")
    start_index = bisect.bisect_right(keyframes, start_s) - 1
    snapped_start_s = keyframes[start_index] if start_index >= 0 else 0.0
    end_index = (
        bisect.bisect_right(keyframes, end_s)
        if end_strict
        else bisect.bisect_left(keyframes, end_s)
    )
    snapped_end_s = (
        keyframes[end_index]
        if end_index < len(keyframes)
        else video_duration_s
    )
    if snapped_end_s is not None and snapped_end_s <= snapped_start_s:
        raise ValueError(
            "keyframe snapping produced an invalid range: "
            f"{snapped_start_s} to {snapped_end_s}"
        )
    return snapped_start_s, snapped_end_s


def snap_ranges_to_keyframes(
    ranges: list[tuple[float, float]],
    keyframes: list[float],
    *,
    video_duration_s: float,
) -> list[tuple[float, float]]:
    """Expand multiple ranges to surrounding keyframe boundaries."""
    snapped_ranges = [
        snap_range_to_keyframes(
            start_s,
            end_s,
            keyframes,
            video_duration_s=video_duration_s,
        )
        for start_s, end_s in ranges
    ]
    if any(end_s is None for _, end_s in snapped_ranges):
        raise ValueError("video duration is required after the final keyframe")
    return [(start_s, end_s) for start_s, end_s in snapped_ranges]


class WindowManager:
    def __init__(self, window_name='Frame Window'):
        self.window_name = window_name

    def __enter__(self):
        cv2.namedWindow(self.window_name)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        while cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) > 0:
            if cv2.waitKey(1) != -1:
                break
        cv2.destroyAllWindows()


class WindowClosed(Exception):
    pass


def mse(image1, image2):
    """Calculate Mean Squared Error between two images."""
    return np.mean((image1.astype(np.float32) - image2.astype(np.float32)) ** 2)


def prepare_mse_comparison_box(image_bgr):
    """Return the resized central grayscale comparison box."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    center_region = gray[h // 4:3 * h // 4, w // 4:3 * w // 4]
    return cv2.resize(center_region, RESIZE_DIM_FOR_MSE).astype(np.float32)


def calculate_mse_between_comparison_boxes(
    frame_box,
    reference_box,
    *,
    bounded_normalize_luminance=False,
    max_luminance_offset=20.0,
    max_luminance_gain_delta=0.3,
    min_luminance_correlation=0.85,
):
    """Calculate MSE between already prepared grayscale comparison boxes."""
    if not bounded_normalize_luminance:
        return float(mse(reference_box, frame_box))
    if max_luminance_offset < 0 or max_luminance_gain_delta < 0:
        raise ValueError("luminance correction bounds must be non-negative")
    if not -1.0 <= min_luminance_correlation <= 1.0:
        raise ValueError("min_luminance_correlation must be between -1 and 1")
    frame_values = frame_box.astype(np.float32, copy=False)
    reference_values = reference_box.astype(np.float32, copy=False)
    frame_centered = frame_values - np.mean(frame_values)
    reference_centered = reference_values - np.mean(reference_values)
    frame_std = float(np.std(frame_values))
    reference_variance = float(np.mean(reference_centered * reference_centered))
    if frame_std <= 1e-6 or reference_variance <= 1e-6:
        return float("inf")
    correlation = float(
        np.mean(frame_centered * reference_centered)
        / (frame_std * np.sqrt(reference_variance))
    )
    if correlation < min_luminance_correlation:
        return float("inf")
    gain = float(
        np.clip(
            np.mean(frame_centered * reference_centered) / reference_variance,
            1.0 - max_luminance_gain_delta,
            1.0 + max_luminance_gain_delta,
        )
    )
    offset = float(
        np.clip(
            np.mean(frame_values) - gain * np.mean(reference_values),
            -max_luminance_offset,
            max_luminance_offset,
        )
    )
    return float(mse(gain * reference_values + offset, frame_values))


def calculate_mse_between_frames(
    frame_bgr,
    ref_img,
    *,
    normalize_luminance=False,
    bounded_normalize_luminance=False,
    max_luminance_offset=20.0,
    max_luminance_gain_delta=0.3,
    min_luminance_correlation=0.85,
):
        """Calculate center-box grayscale MSE with optional luminance correction."""
        if bounded_normalize_luminance and normalize_luminance:
            raise ValueError(
                "normalize_luminance and bounded_normalize_luminance are exclusive"
            )
        if max_luminance_offset < 0 or max_luminance_gain_delta < 0:
            raise ValueError("luminance correction bounds must be non-negative")
        if not -1.0 <= min_luminance_correlation <= 1.0:
            raise ValueError("min_luminance_correlation must be between -1 and 1")
        frame_box = prepare_mse_comparison_box(frame_bgr)
        reference_box = prepare_mse_comparison_box(ref_img)

        if normalize_luminance:
            frame_std = np.std(frame_box)
            reference_std = np.std(reference_box)
            frame_box = (frame_box - np.mean(frame_box)) / max(frame_std, 1e-6)
            reference_box = (
                reference_box - np.mean(reference_box)
            ) / max(reference_std, 1e-6)
            return float(mse(reference_box, frame_box))
        return calculate_mse_between_comparison_boxes(
            frame_box,
            reference_box,
            bounded_normalize_luminance=bounded_normalize_luminance,
            max_luminance_offset=max_luminance_offset,
            max_luminance_gain_delta=max_luminance_gain_delta,
            min_luminance_correlation=min_luminance_correlation,
        )

import numpy as np

def _compute_entropy(data: np.ndarray) -> float:
    """
    Shannon entropy for 2D (H,W) or 3D (H,W,C) uint8 images.
    For multi-channel, computes entropy per channel and returns the average.
    """
    if data is None or data.size == 0:
        return 0.0

    if data.ndim == 2:  # grayscale -> treat as (H, W, 1)
        data = data[..., None]
    elif data.ndim != 3:
        raise ValueError(f"Expected 2D or 3D array, got shape {data.shape}")

    h, w, c = data.shape
    flat = data.reshape(-1, c)

    # Ensure integer type for bincount
    flat = flat.astype(np.int64, copy=False)

    entropies = np.empty(c, dtype=float)
    for ch in range(c):
        counts = np.bincount(flat[:, ch], minlength=256).astype(float)
        total = counts.sum()
        if total == 0:
            entropies[ch] = 0.0
            continue
        p = counts / total
        p = p[p > 0.0]
        entropies[ch] = -np.sum(p * np.log2(p))

    return float(entropies.mean())

def get_frames_estimate(video_file):
    cap = cv2.VideoCapture(video_file)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else None
    fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 25.0  # Default FPS if unavailable
    cap.release()
    return total_frames, fps



class EtaTqdm(tqdm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._eta_str: str | None = None
        self._user_postfix = OrderedDict()
        self._eta_enabled = True

    def _compute_eta(self):
        if not self._eta_enabled:
            self._eta_str = None
            return
        d = self.format_dict
        n = d.get("n")
        total = d.get("total")
        elapsed = d.get("elapsed")
        if n and total and elapsed and n > 0:
            remaining_seconds = elapsed * (total / n - 1)
            self._eta_str = str(timedelta(seconds=int(remaining_seconds)))
        else:
            self._eta_str = None

    def _combined_postfix(self):
        # if user explicitly set 'eta' or no ETA available, just use theirs
        if "eta" in self._user_postfix or self._eta_str is None:
            return self._user_postfix
        combined = OrderedDict( # Pushes the ETA to the front of the dictionary
            [("eta", self._eta_str), *self._user_postfix.items()]
        )
        return combined
        
    def set_postfix(self, ordered_dict=None, refresh=True, **kwargs):
        ordered_dict = ordered_dict or {}
        # preserves ordered_dict order, then appends kwargs in order
        self._user_postfix = OrderedDict(ordered_dict, **kwargs)
        return super().set_postfix(self._combined_postfix(), refresh=refresh)

    def update(self, n=1):
        if self.total is not None and n > 0:
            n = min(n, max(0, self.total - self.n))
        result = super().update(n)
        self._compute_eta()
        super().set_postfix(self._combined_postfix(), refresh=False)
        return result

    def advance_skipped(self, n, *, refresh=True):
        """Advance visible progress over work intentionally skipped by seeking."""
        if n <= 0:
            return
        self.n += n
        self.last_print_n = self.n
        self.last_print_t = self._time()
        self.miniters = 1
        self._eta_str = None
        self._eta_enabled = False
        if refresh:
            self.refresh()

    def close(self):
        # tqdm treats progress beyond a known total as an unknown-total bar.
        # Clamp accumulated timestamp updates so numeric bar formats remain valid.
        if self.total is not None and self.n > self.total:
            self.n = self.total
            self.last_print_n = min(self.last_print_n, self.total)
        return super().close()

def robust_scale_from_baseline(X, n_baseline=1000, eps=1e-9):
    """
    Robustly scale multivariate time-series features using
    only an initial baseline segment.

    Parameters
    ----------
    X : np.ndarray
        Shape: (num_samples, num_features)

    n_baseline : int
        Number of initial samples used as the baseline.

    eps : float
        Small constant to avoid division by zero.

    Returns
    -------
    X_scaled : np.ndarray
        Robustly scaled array with same shape as X.
    """

    baseline = X[:n_baseline]

    median = np.median(baseline, axis=0)

    q75 = np.percentile(baseline, 75, axis=0)
    q25 = np.percentile(baseline, 25, axis=0)

    iqr = q75 - q25

    X_scaled = (X - median) / (iqr + eps)

    return X_scaled            
