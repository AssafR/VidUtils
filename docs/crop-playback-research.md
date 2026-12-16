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

## Square-pixel crop presets

These presets are available to the opt-in size snap. The listed display
ratios assume SAR 1:1.

| Family | Raster | Display ratio |
|---|---|---|
| Square-pixel SD | 640×480, 768×576 | 4:3 |
| 576-line widescreen | 1024×576 | 16:9 |
| Cropped HD, Scope-style | 1280×536, 1280×544 | ≈2.39:1, ≈2.35:1 |
| Custom cropped HD | 1280×576 | 20:9 |
| Cropped HD | 1280×640, 1280×692 | 2:1, ≈1.85:1 |
| HD and UHD | 1280×720, 1920×1080, 3840×2160 | 16:9 |
| Digital cinema Flat | 1998×1080, 3996×2160 | 1.85:1 |
| Digital cinema Scope | 2048×858, 4096×1716 | ≈2.39:1 |

Start with the aligned crop and try changes of up to four pixels per edge.
Respect the detector's recommended crop, the effective dimension multiple,
and crop-origin alignment. Restore pixels only on detected matte edges and
only where doing so doesn't restore more measured disturbance. Prefer fewer
pixel changes, then a smaller center shift. A known non-square SAR is
ineligible. An unknown SAR can match a raster without asserting a display
ratio. When the plan uses a square-pixel preset, the automatic MKV 16:9
override is skipped. The planner leaves SAR metadata as supplied by the
source and doesn't resize.
