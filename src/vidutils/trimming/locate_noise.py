import cv2
from vidutils.trimming.save_frame_from_file import iter_frame_metrics_rows
from vidutils.trimming.streaming_regime import (
    FinalRegimeBreakDetector,
    iter_metrics_with_jump_ratios,
    make_row_regime_break_detector,
)
from vidutils.core.utils import EtaTqdm, get_frames_estimate
from vidutils.core.vidfile_iterator import get_frame_iterator_from_file, get_frames_from_iterator
from vidutils.core.display_utils import display_thumbnails_from_frames


def locate_noise(video_path):
    total_frames, fps = get_frames_estimate(video_path)

    frame_iterator = get_frame_iterator_from_file(video_path)
    frames = get_frames_from_iterator(frame_iterator)

    # sum=0
    # for frame_no, frame_bgr in EtaTqdm(image_iterator, total=frames, desc="Processing frames"):

    # 1) Compute frame-level metrics (no inner tqdm here).
    rows = iter_frame_metrics_rows(frames, total_frames, fps, use_tqdm=False)

    # 2) Enrich rows with short/long stats + jump ratio on laplacian_variance.
    enriched_rows = iter_metrics_with_jump_ratios(
        rows,
        numerator_mode="percentile",
        percentile_q=0.75,
        short_name="lap_short",
        long_name="lap_long",
        jump_name="lap_jump_ratio"
        )

    # 3) Track the last upward crossing of a jump-ratio threshold on those rows.
    det = make_row_regime_break_detector(threshold=1.5, value_key="lap_jump_ratio", frame_key="frame")

    pbar = EtaTqdm(enriched_rows, total=total_frames, desc="Jump ratio")
    for row in pbar:
        det.consume(row)
        pbar.set_description(f"Frame {row['frame']} - Jump Ratio: {row['lap_jump_ratio']:.3f}")
    return det.result()


    # display_frame_window_around_index(sys.argv[1], 270, k=24, thumbs_per_row=10)
