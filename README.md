# VidUtils
Experiments with video processing.

For reference-image break detection, see [the break detection guide](CUT_BREAKS.MD).
`locate_breaks.py` uses the decoded Y (luma) plane for grayscale matching
when supported. Use `--use-bgr` for BGR-derived grayscale with a converter
reused across frames.
