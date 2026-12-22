"""Command-line interface for locate_noise."""

import pathlib
import sys

from vidutils.core.display_utils import display_frame_window_around_index
from vidutils.trimming import locate_noise


def main():
    # read_save_frame_from_file()

    #  frame_no, frame_bgr = find_first_dissimilar_frame(sys.argv[1], 'data/samples/saved_frame_6.jpg', min_frame=6, mse_threshold=1000.0)
    #  if frame_no is not None:
    #     print(f"First dissimilar frame found: Frame {frame_no}")
    #     cv2.imshow('Dissimilar Frame', frame_bgr)
    #     cv2.waitKey(0)
    #     cv2.destroyAllWindows()

    print("sys.executable:", sys.executable)
    print("sys.version:", sys.version)
    print("cwd:", pathlib.Path().resolve())


    print("Looking for the last proper frame before noise/black frames start...")

    last_break = locate_noise.locate_noise(sys.argv[1])
    if last_break is not None:
        print(f"Last upward cross: {last_break.index}, {last_break.value:.3f}, {last_break.x:.3f}")
    else:
        print("No crossing under current rule")

    # Display the last 10 frames before the last upward cross in a grid using display_frame_window_around_index
    display_frame_window_around_index(sys.argv[1], last_break.index, k=48, thumbs_per_row=12)


if __name__ == "__main__":
    raise SystemExit(main())
