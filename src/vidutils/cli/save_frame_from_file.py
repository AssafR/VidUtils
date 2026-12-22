"""Command-line interface for save_frame_from_file."""

import sys

import cv2

from vidutils.trimming import save_frame_from_file


def main():
    # read_save_frame_from_file()

    #  frame_no, frame_bgr = find_first_dissimilar_frame(sys.argv[1], 'data/samples/saved_frame_6.jpg', min_frame=6, mse_threshold=1000.0)
    #  if frame_no is not None:
    #     print(f"First dissimilar frame found: Frame {frame_no}")
    #     cv2.imshow('Dissimilar Frame', frame_bgr)
    #     cv2.waitKey(0)
    #     cv2.destroyAllWindows()


    print("Looking for the last proper frame before noise/black frames start...")
    frame_no, frame_bgr = save_frame_from_file.find_last_proper_video_frame(sys.argv[1], mean_threshold=0.0, local_entropy_threshold=500, debug_csv="frame_metrics.csv")
    if frame_no is not None:
        print(f"Last non-noise frame found: Frame {frame_no}")
        cv2.imshow('Dissimilar Frame', frame_bgr)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
