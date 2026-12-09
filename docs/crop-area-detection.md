# Reusing crop area detection

## Desktop review tool

Run `uv run vhs_review_app.py` from the repository root. The project's
interpreter needs Tkinter. Select a capture or paste its local path and choose **Analyze**.
You can also prefill the source box with `uv run vhs_review_app.py "capture.mkv"`.
The app samples crop and cadence evidence and shows three tabs:

- **Crop & tilt** shows measured edge insets, observed ranges, field depths
  for recurring VHS tilt, subtitle limits, and the raw and aligned crops.
- **Interlacing & telecine** shows the recommendation, sample coverage, and
  window counts. Use the treatment selector to make an explicit choice
  after reviewing ambiguous evidence.
- **FFmpeg command** shows a copyable command for Command Prompt or PowerShell and explains the
  filter and delivery settings. The customer preset uses H.264 NVENC,
  normalized mono AAC, and a sibling `_CUSTOMER.mp4` output. One-frame-per-field
  deinterlacing adds the planned output rate to the name (for example,
  `_CUSTOMER_50p.mp4` for 25 fps input). It requires a
  compatible FFmpeg build and NVIDIA hardware when run later. The command
  refuses to overwrite an existing output and preserves source display
  geometry without the reference batch file's fixed 4:3 override.

Alignment, treatment, and CUDA cleanup can be changed without rescanning.
The **MKV** and **H.265** checkboxes work independently. MKV changes the
extension and omits MP4 faststart. H.265 selects HEVC NVENC Main at CQ 25.
The app analyzes the source and generates a command for review.

## Detector and planner APIs

The detector measures black borders, capture noise, and bottom-edge tilt in
original decoded pixels. It returns a crop recommendation and diagnostics.
Callers decide whether and how to apply the crop.

| Module | Responsibility |
|---|---|
| `crop_edge_measurement.py` | Measure four independent edges on one decoded frame. |
| `crop_area_detection.py` | Combine observations across frames and apply subtitle constraints to recommend a crop. |
| `crop_subtitles.py` | Identify subtitle foreground in mattes. These heuristics are internal to the detector. |
| `crop_video.py` | Decode a file and run seeded sampling or a sequential scan. The frame-index sampler is also usable on its own. |
| `crop_previews.py` | Render yellow crop shading or picture/crop outlines on an original frame. |

Existing imports from `crop_area_detection` continue to work.

## Plan a crop for FFmpeg

Run `uv run crop_plan.py "capture.mkv"` to print the raw detector crop, the
aligned crop, and a ready-to-copy FFmpeg crop filter. The default is mod 2
dimensions and even origins for direct cropping in 4:2:0. Use `--mod 8` or
`--mod 16` to prefer stricter dimension alignment. The planner falls back to
mod 2 if the preferred multiple cannot be reached by retaining up to
`--max-restore` pixels per edge (default 3). It never removes pixels beyond
the detector's recommendation. Use `--x-step 1 --y-step 1` if your filter chain
crops in full chroma before converting to 4:2:0. These flags set alignment
only. The supplied crop filter does not convert the pixel format.

The report uses source SAR when available. Use `--sar 16:15` (or your verified
value) to override it. The nearest standard display ratio is informational.
The planner emits a filter fragment without running an encode. Assemble
cadence or detelecine filters separately and choose crop alignment for the
pixel format and field layout at the point where the crop runs.

### Combine crop and cadence parameters

Run `uv run vhs_ffmpeg_plan.py "capture.mkv"` to sample cadence directly.
The default is 12 consecutive windows of 51 frames each, in addition to
the crop sampler's 100 isolated frames. Configure cadence with
`--cadence-windows` and `--cadence-window-frames`. Supply
`--trace "clip-crop-16.csv"` to reuse a cadence trace from the same capture.
For direct video analysis, an inconclusive initial sample can trigger up to
three additional rounds of non-overlapping cadence windows, each up to the
configured count. The default total budget is 48 windows. This also applies
in the desktop app. Sampling stops early when the result is no longer
inconclusive and coverage is sufficient for the mixed-delivery vote, or no
new window fits.

For customer delivery, mixed votes between keeping frames as-is and
possible field-rate motion can select a treatment. Require at least four
decisive windows and at least one-third of all windows to be decisive.
Deinterlace wins at 60% of decisive votes and keeping frames wins at 80%.
The desktop app selects the winner and shows a warning. Mixed votes
involving field matching or detelecine still require review.
The command prints the interlacing
recommendation, raw and aligned crops, and one combined `-vf` argument.
Within-frame pairing retains the input rate with progressive field metadata.
Cross-frame pairing selects field matching ahead of crop. Mixed, inconclusive,
possible field-rate, and possible 3:2 results require review before a chain
is emitted. After confirming field-rate motion, pass
`--treatment deinterlace` for CPU BWDIF with one output frame per field.
Automatic detelecine is deferred until real footage validates the path.
For independently verified constant-frame-rate hard 3:2 footage, use
`--treatment detelecine`. It emits field matching, single-rate BWDIF for
frames still flagged as interlaced, and five-frame-cycle decimation before
crop. A 30000/1001 fps input becomes 24000/1001 fps without forcing a frame
rate. A synthetic 3:2-like recommendation alone does not authorize this
treatment. Review field order and the result on a short moving segment first.

Use `--cuda-cleanup` to append the reference batch script's bilateral filter
after crop and upload. Its NVENC, audio, container, and output naming options
remain separate. When copying the generated `-vf` into that script, review
the fixed 4:3 aspect override and the fixed 50p output suffix separately.

```python
from crop_area_detection import analyze_crop_frames
from crop_edge_measurement import measure_frame_edges
from crop_previews import shade_crop
from crop_video import analyze_crop_video, stratified_frame_indices

indices = stratified_frame_indices(total=10_000, count=100, seed=0)
result = analyze_crop_video("capture.mkv", sample_count=100, seed=0)
print(result.rectangle)
print(result.edges["bottom"].tilt_extent)
print(result.edges["bottom"].subtitle_limit)

# With arrays from your own decoder:
observations = measure_frame_edges(original_frame)
if observations:
    print(observations["bottom"])
result = analyze_crop_frames([original_frame])
preview = shade_crop(original_frame, result)
```

Inputs are uint8 grayscale or BGR arrays at the source resolution. For an
already-decoded still, `analyze_crop_frame` is a shorthand. The rectangle is
`(x0, y0, x1, y1)` with exclusive right and bottom coordinates, so the kept area
is `frame[y0:y1, x0:x1]`. Per-edge values are inward pixel counts.

`measure_frame_edges` returns a dictionary keyed by `left`, `right`,
`top`, and `bottom`. Each immutable `EdgeObservation` contains the
candidate `inset`, `defect_types`, `visibility_weight`, and optional
`field_depths` in even/odd original-row order. An empty dictionary means
the frame lacks usable picture evidence. A zero inset in a returned
observation means that edge had no detected defect. These observations
are suitable for diagnostics or a downstream crop policy of your own.
For a subtitle-aware recommendation, use `analyze_crop_frame` or
`analyze_crop_frames`, which inspect the original pixels for text.

The video adapter selects one seeded random frame per interval. It retries
failed seeks within the same interval. Use `sample_count=None` to read the
whole video. In that mode, `sample_every` sets the picture-analysis stride and
every decoded frame contributes subtitle evidence. A sampled run can miss
brief subtitles. Check `sampled` and `frames_analyzed` when interpreting a result.

The analyzer first measures bars and disturbed scanlines in each sampled frame.
It then combines edge depths using nearby picture brightness as a bounded
weight. Subtitle checks use the most restrictive credible bound observed.
Review `active_picture_inset`, `tilt_extent`, and `recommended_crop` independently
when evaluating a subtitle-limited crop. Top-edge tilt detection is deferred.
On an edge with confirmed recurring tilt, the crop suggestion covers the
larger of the picture inset and tilt depth. Subtitle caps apply only to
edges without confirmed tilt. Tilt depth is measured from the original
edge and already includes any outer black strip. The alignment step may
retain a row to meet the output dimension requirement.
Side margins protect bright foreground when it lines up with other
glyph-like components in the lower third of the picture. This is tuned
for burned-in subtitles near the bottom. The top and bottom matte checks
use their existing rules.

## Current design: independent frame measurements

The detector measures each frame independently and combines the observations
across the clip. It compares neighboring scanlines within a frame for tilt
evidence. It does not compare consecutive video frames for motion, scanline
stability, or subtitle persistence. This also applies in full-scan mode.

Single-frame tests check spatial boundaries. Multi-frame tests check
aggregation, including whether a one-frame tracking glitch is rejected and
whether a subtitle on a frame skipped for picture analysis still limits the
crop. The video fixture tests exercise clip-wide consensus across sampled
frames.

The deterministic synthetic cases in `tests/test_crop_area_detection.py` are
kept as executable fixtures with their expected depths. They cover asymmetric
borders, intermittent tracking damage, uneven field depths, and priority
of confirmed tilt over subtitle candidates. Run them and the media fixture checks with
`uv run pytest -q tests/test_crop_area_detection.py`.
