# Crop output and desktop playback questions

## Reference capture

The archived Buffy capture is stored at 720×576. The detector recommends
cropping 3 px left, 13 px right, 0 px top, and 12 px bottom, yielding
704×564. The planner's direct 4:2:0 preset keeps the crop origin even by
retaining one column per side, yielding 706×564. The video reader reported
SAR 1:1. The intended display geometry of the capture still needs verification.

## Questions to revisit

- Does 706×564 play correctly in the desktop players and hardware decoding
  paths we intend to use? Do any actual delivery targets require mod 8,
  mod 16, or a fixed canvas?
- Was the archived Buffy capture intended to display with square pixels,
  or was the 720×576 raster intended to display at 4:3? Check container and
  stream metadata and compare a short sample against a known-good reference
  or reliable geometry in the image.
- If SAR 1:1 is correct, should the desktop copy retain 706×564 and its
  roughly 1.252:1 display ratio? If SAR 16:15 is verified for the source,
  should the copy retain 706×564 with that SAR (roughly 1.335:1), or use a
  square-pixel equivalent near 752×564? Compare playback and the cost of
  resampling. Proximity to 4:3 is a clue and does not validate the source SAR.
- If a target requires a standard canvas, is padding preferable to resizing
  for these captures? Compare a native-size crop, a proportionally scaled
  square-pixel copy, and a padded copy while preserving subtitle clearance.
- Where should cadence correction, detelecine or deinterlacing, crop,
  scaling, and pixel-format conversion sit in the final FFmpeg filter chain?
  Verify alignment against the pixel format and field layout at the point
  where the crop runs.

Keep source crop geometry and playback formatting as separate decisions.
Record source dimensions, raw and aligned crops, the SAR value and its
provenance, display aspect ratio, and any scale or padding in the test report.
