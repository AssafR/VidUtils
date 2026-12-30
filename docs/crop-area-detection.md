# Reusing crop area detection

## Desktop review tool

Run `uv run vhs-review` from the repository root. The project's
interpreter needs Tkinter. Select a capture or paste its local path and choose **Analyze**.
You can also prefill the source box with `uv run vhs-review "capture.mkv"`.
The app samples crop and cadence evidence and shows three tabs:

- **Crop & tilt** shows measured edge insets, observed ranges, field depths,
  subtitle limits, and the raw and aligned crops. See [Bottom tilt above a
  black border](#bottom-tilt-above-a-black-border) for a worked example.
- **Interlacing & telecine** shows the recommendation, sample coverage, and
  window counts. Use the treatment selector to make an explicit choice
  after reviewing ambiguous evidence.
- **FFmpeg command** shows a copyable command for Command Prompt or PowerShell and explains the
  filter and delivery settings. The desktop default uses H.265 NVENC,
  audio selected by the channel classifier, and a sibling `_CUSTOMER.mkv` output. One-frame-per-field
  deinterlacing adds the planned output rate to the name (for example,
  `_CUSTOMER_50p.mkv` for 25 fps input). See [How the planner chooses
  FPS and preserves sync](vhs-frame-rate-and-sync.md) for the timestamp
  checks and a worked 31 vs. 29.97 fps example. It requires a
  compatible FFmpeg build and NVIDIA hardware when run later. The command
  refuses to overwrite an existing output and preserves source display
  geometry without the reference batch file's fixed 4:3 override.
  The **Display aspect** dropdown offers familiar cinema and TV ratios.
  The default preserves source pixel aspect. The app suggests a nearby
  preset within 2% of the cropped display ratio, assuming square pixels
  when source SAR is unavailable. Use **Use suggested ratio** or choose
  an explicit preset to tag the output without resizing. FFplay previews
  the same selection. The conversion CLI accepts `--aspect suggested`
  or a ratio such as `--aspect 11:5`.

Alignment, treatment, and CUDA cleanup can be changed without rescanning.
Enable **Snap size** or pass `--snap-size` on the CLI to try a nearby
[square-pixel crop preset](crop-playback-research.md#square-pixel-crop-presets).
The **MKV** and **H.265** checkboxes are checked by default and work independently. MKV changes the
extension and omits MP4 faststart. The desktop CQ dropdown defaults to
26 for HEVC NVENC Main and 23 for H.264. The CLI defaults are unchanged.
The app analyzes the source and generates a command for review.
**Preview in FFplay** plays the planned video and audio filters and display
aspect ratio without encoding. CQ, codecs, and container settings apply
only to the encode. FFplay must be on PATH.

### Audio delivery

The app and converter inspect the first audio stream. A one-channel source
is mono by definition. For two-channel audio, the classifier compares the
left-minus-right RMS with channel RMS on audible samples from an initial eight
short windows. One positive gain per channel per window corrects a steady
level difference for comparison when both channels are audible. It does not
change delivery levels. A varying balance can still produce a residual.
Low channel difference across enough audible windows supports dual-mono.
Silent or unreadable samples cannot establish dual-mono.

If at least three audible windows all have the same active channel and
the other stays near the noise floor, delivery selects the active channel.
Before dropping a channel, the planner checks the opening and closing
1.5 seconds when the initial samples leave room at both ends. A switch
from left to right on cassette 34 NTSC happens before the first midpoint
sample. Both channels carry program audio at different times.
The quieter channel must stay below -60 dBFS RMS, at least 30 dB below
the active channel, and below about -46 dBFS peak in those windows.

House cassette `Barak 0135`, recording `_01`, is the reference for a
quieter copy that is above the noise floor. When the initial windows give
some bleed evidence but disagree in strength, the classifier checks up to
eight more non-overlapping windows. It requires at least five strong votes
and either two-thirds strong votes or at least 90% compatible windows with
at least 40% strong votes. The latter covers the consistent quieter-copy
pattern observed in House `_02`. A strong
vote requires 15 dB dominance, at least 0.85 correlation after shifting by
up to one millisecond, and unexplained quieter-channel RMS within 8% of
the louder channel. A compatible window meets the same dominance and
residual limits but can have correlation as low as 0.80. Uncertain windows
may abstain. Evidence favoring the
other channel or substantial conflicting audio blocks the downmix. The
exact shift can vary by window.

If those votes still fall short and there is no conflicting audio, the
classifier can sample up to 32 windows total. The dominant-channel fallback
requires at least 12 usable windows. The same channel must be louder in every
usable window and at least 15 dB louder in 90% of them. At least 40% of
usable windows, with a minimum of five, must still give strong copy evidence.
The audio report shows the dominance count when this fallback determines
the result.

For suspected muffled copies, run
`uv run audio-bleed-diagnostic "capture.mkv" --dominant right`.
It seeks to up to 16 deterministic windows, aligns left and right, and
fits a gain-only model and a constrained mixture of low-pass filters on
alternating windows. Residuals are reported on the held-out windows as a
share of both the quieter and louder channel RMS. This is a diagnostic
and does not change the delivery classifier. The reproducible synthetic
controls are in `tests/test_audio_bleed_diagnostic.py`.

House cassette Barak 0135 measurements (median held-out residual):

| Capture | Gain only, relative to quieter channel | Muffling model, relative to quieter channel | Muffling model, relative to louder channel |
|---|---:|---:|---:|
| _01 | 53.3% | 53.1% | 7.2% |
| _02 | 55.5% | 55.7% | 7.7% |
| _03 | 55.0% | 54.4% | 7.5% |
| _05 | 52.6% | 52.3% | 7.8% |
| _07 | 45.7% | 45.5% | 7.4% |

The simple low-pass model improved the synthetic positive control but did
not materially improve the House captures. These figures measure residual
energy and do not identify whether the residual contains distinct audio.

When the ordinary mono test fails, the planner can classify a pair as
likely mono with a timing offset. It searches within one millisecond for
a clear positive correlation peak. At least three informative windows
must agree on the same nonzero sample offset, with aligned correlation
of at least 0.99. The report gives the lag and minimum aligned correlation.
Delivery uses the left channel only before loudness normalization so
that mixing two slightly offset copies cannot create comb filtering.

Future polarity handling could compare both the sum and difference of the
level-matched channels and require a consistent polarity result across
audible windows. Opposite-polarity channels must be corrected before a
mono downmix, or delivered using one channel to avoid cancellation. The
current classifier preserves both channels in that case.

Confirmed mono uses the existing loudness normalization and one-channel AAC
at 80 kb/s. Otherwise the planner copies existing AAC or encodes to AAC
without downmixing. Files without an audio stream are delivered video-only.
The planner requires a detected audio track in the FFmpeg mapping. AAC
stream copy includes leading packets without keyframe flags
(`-copyinkf:a`) for older split files. `-abort_on empty_output_stream`
makes FFmpeg report failure if any mapped output stream gets zero packets.
The command explanation reports the decision and the audible-window count.

## Command-line conversion

Use the desktop app's defaults without opening its window:

```powershell
uv run vhs-review --non-interactive "E:\Episodes\Buffy\Buffy*.mkv" --mod 8 --snap-size
```

This prints a plan per matched file. Add `--encode` to run FFmpeg for
each usable plan. It processes quoted wildcards in sorted order, skips
generated `_CUSTOMER` files in wildcard matches, and continues past
files that need attention. Each file has its own terminal progress bar
for cadence, crop, and audio analysis. It uses stderr and is hidden when
stderr is redirected. Explicit file paths can also be supplied
together. The desktop defaults are MKV, H.265 and CQ 26. Use `--mkv` or
`--mp4`, `--265` or `--264`, `--cuda-cleanup` or `--no-cuda-cleanup`,
and `--snap-size` or `--no-snap-size` for the checkboxes. Set `--cq`,
`--mod`, `--aspect`, or `--treatment` to override the corresponding
dropdown. Run `uv run vhs-review --non-interactive --help` for
all options.

`uv run vhs-convert "capture.mkv" --mkv --265` analyzes the source,
prints the crop and cadence evidence, explains the delivery plan, prints the
FFmpeg command, and executes it. It uses the same analysis and delivery
planner as the desktop app. Add `--dry-run` to review the plan first.
Use `--help` for output, alignment, sampling, and treatment overrides.
If the evidence requires a treatment decision, the script exits with
status 2 before encoding. FFmpeg failures return FFmpeg's exit status.
The script requires FFmpeg on PATH and the same NVENC support as the app's
customer preset.

## Detector and planner APIs

### Shared frame analysis and corner logos

```python
from vidutils.crop.crop_area_detection import CropDetector, resolve_crop
from vidutils.crop.crop_video import analyze_video_frames
from vidutils.crop.logo_detection import LogoDetector

batch = analyze_video_frames("capture.mkv", {
    "crop": CropDetector(),
    "logo": LogoDetector(),
}, sample_count=100)
crop = resolve_crop(batch.results["crop"], logos=batch.results["logo"])
```

Detectors implement `observe(frame)` and `finish()`. They receive the
same decoded frame, source frame index, and lazily computed grayscale
array. Use just `LogoDetector()` for a separate project, or pass a known
`picture_bounds=(x0, y0, x1, y1)` to check picture-relative corners as well.
The crop workflow checks full-frame corners in the same pass as matte and
subtitle detection. Cadence and audio still use their own sampling passes.

For MPEG transport streams (`.ts`, `.mts`, and `.m2ts`), the crop
and cadence samplers use the shared PyAV reader in `video_sampling.py`.
The sampling policies choose their targets as before. The reader seeks
back to a keyframe with a two-second lead-in, decodes forward to the
target presentation timestamp, and retries incomplete reads once with
a five-second lead-in. This gives the decoder a chance to receive codec
headers and reference frames before the sample. The reader returns actual
timestamps and can read a single frame or a consecutive window. Cadence
sampling stops at a timestamp gap instead of comparing across it.

The logo detector looks for persistent bright components in the outer 25%
of the width and outer 20% of the height. A component needs at least six
matching samples, 80% support, coverage over at least half the sampled
timeline, and evidence of changing scenes. Faint, animated, or irregularly
present marks may not qualify. A single still cannot establish persistence.

Once the detector finds the bright part of a logo, it looks a little farther
above and below it for faint details. A faint detail counts as part of the
logo when it keeps showing up in the same spot across sampled frames.
This is how the detector picks up the faint arc above the `yes.Base` lettering.

The detector dilates the confirmed footprints with an 81×17 rectangular
kernel to search up to 40 pixels sideways and 8 pixels vertically for
nearby fragments. At each pixel position, it counts how many sampled frames
have decoded luma of at least 40 on the 0–255 scale. It adds the pixel to
the footprint if the count reaches 80% of all samples. With 100 sampled
frames, that means at least 80 hits at that exact position.

A fragment can stay in the same place even when its outline varies enough
to fail component matching. Counting individual pixels recovers the stable
parts of that fragment, so the cropper can exclude them from the subtitle
check. Requiring a confirmed logo nearby and repeated hits limits the
effect of isolated bright objects and transient subtitles. The detector
skips this expansion if more than half of the corner region is persistently
bright.

Each confirmed mark retains its pixel footprint. Use
`build_logo_mask(frame.shape, marks, padding=2)` to build a binary uint8
mask for inpainting, or add `feather=2` for a graded fringe suitable for
compositing. The helper only renders a mask.

For subtitle protection, the crop resolver uses marks wholly inside the
measured matte. It dilates their footprints with an elliptical kernel with
a 10 px radius in the top matte and a 2 px radius in the bottom matte.
The wider top margin covers faint logo edges. The tighter bottom margin
limits overlap with subtitles. The resolver clips the padded mask at the
picture boundary, clears the masked pixels from cached foreground masks,
and reruns subtitle detection. Other glyphs can still cap the crop.

The report shows how logo exclusion changed each affected subtitle cap and
identifies the source frame and box for any remaining horizontal cap.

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

Run `uv run crop-plan "capture.mkv"` to print the raw detector crop, the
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

Run `uv run vhs-ffmpeg-plan "capture.mkv"` to sample cadence directly.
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
Cross-frame pairing selects field matching ahead of crop. Single-rate BWDIF
then handles frames that field matching still marks as interlaced. Mixed, inconclusive,
possible field-rate, and possible 3:2 results require review before a chain
is emitted. After confirming field-rate motion, pass
`--treatment deinterlace` for CPU BWDIF with one output frame per field.
This yields 50p from 25 interlaced pictures/s or 59.94p from 30000/1001.
The [frame-rate and sync guide](vhs-frame-rate-and-sync.md) explains how
the planner resolves conflicting rates and keeps field timestamps through NVENC.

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
from vidutils.crop.crop_area_detection import analyze_crop_frames
from vidutils.crop.crop_edge_measurement import measure_frame_edges
from vidutils.crop.crop_previews import shade_crop
from vidutils.crop.crop_video import analyze_crop_video, stratified_frame_indices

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
`field_depths` in even/odd original-row order. On the bottom edge,
`wide_tilt_depth` records a possible large displacement in that frame.
Clip analysis checks how often the boundary recurs before using it.
An empty dictionary means
the frame lacks usable picture evidence. A zero inset in a returned
observation means that edge had no detected defect. These observations
are suitable for diagnostics or a downstream crop policy of your own.
For a subtitle-aware recommendation, use `analyze_crop_frame` or
`analyze_crop_frames`, which inspect the original pixels for text.

The video adapter selects one seeded random frame per interval in the
middle 75% by default. This avoids opening and closing material such as
menus or slates, but may miss subtitles or layout changes there. Pass
`--sample-ends` to the CLI tools or `end_trim=0` to `analyze_crop_video`
to sample across the whole file. Cadence sampling still spans the whole file.
It retries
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
edge and already includes any outer black strip. Alignment can restore
rows on a clean edge or crop extra rows to cover confirmed tilt.
Side margins protect bright foreground when it lines up with other
glyph-like components in the lower third of the picture. This is tuned
for burned-in subtitles near the bottom. The top and bottom matte checks
use their existing rules.

### Bottom tilt above a black border

#### How the Leigh 01 capture exposed the gap

The investigation started with a report that `vhs-review` missed the
visible bottom band on the 720×576 Leigh 01 original-audio capture.
Replaying the crop analysis reproduced the problem. The detector measured
five black rows, and the default even-size crop would remove only four.

With the default 100 samples and seed 0, 95 frames had usable picture.
Of those, 90 had a bottom inset within the 32-row search area. The first
pass found tilt in 29 of those 90 frames. It needed 46 for a majority.
In 62 frames the measurement stopped at the five black rows.

Comparing scanlines farther into the picture revealed a second transition
with a median horizontal shift of about 80 pixels.
The first pass searches up to 12 pixels in either direction and follows
damage inward from the edge, stopping at a clean row in each field after
bridging isolated gaps. Several quiet rows above the black strip could
therefore hide a much larger shift. The wider search found the boundary
exactly 13 rows from the bottom in 52 frames.

| Leigh 01 bottom measurement | Original | With the wider search |
| --- | ---: | ---: |
| Picture inset (`active_picture_inset`) | 5 | 5 |
| Recurring tilt (`tilt_extent`) | None | 13 |
| Suggested crop (`recommended_crop`) | 5 | 13 |
| Aligned crop (mod 2) | 4 | 14 |

All depths count from the original bottom edge. The 13 rows include the
five black rows and eight rows of displaced picture. Cropping 12 would
leave one affected row, so the planner removes 14 to keep the height even.
The reported field depths of 4 and 5 describe the first pass. Read
`tilt_extent` for the recurring boundary across the clip.

#### How the wider search decides

1. **Find a candidate in each frame.** For bottom insets up to 32 rows
   with a black strip, [the edge detector](../src/vidutils/crop/crop_edge_measurement.py)
   starts at the first picture row and keeps scanning past quiet rows.
   It compares each pair of rows with the pair two rows inward so each
   field lines up with itself. It searches the central 75% of the image
   for shifts larger than 12 pixels, up to 128 pixels in either direction
   or a quarter of the search width, whichever is smaller.
2. **Check both halves of the image.** Each half needs enough detail
   for a reliable match (reference standard deviation of at least 3 on
   the 0–255 scale). At the same offset, normalized correlation must
   improve over zero shift by more than 0.025 in each half. The mean
   score must exceed 0.55 and improve by more than 0.08. The detector
   keeps the boundary with the greatest mean improvement. This limits
   false detections from a slanted object on one side.
3. **Confirm the depth across frames.** [Clip analysis](../src/vidutils/crop/crop_area_detection.py)
   uses these candidates only when the first pass fails to confirm
   tilt. Depths within two rows of the candidate median must account for
   a strict majority of frames with insets up to 32 rows, at least three
   frames, and at least one eighth of all usable frames. The median of
   the agreeing depths becomes `tilt_extent`. A single still can show a
   candidate. Confirmation requires multiple frames.

#### Regression checks

Run `uv run pytest -q tests/test_crop_area_detection.py -k detached` to
reproduce the failure pattern with synthetic frames. The tests generate
a five-row black strip and a soft, displaced band whose boundary varies
from 12 to 14 rows. They also check a clean border, displacement on only
one side, a 50% tie, and shifts at inconsistent depths.

For the original recording, run `uv run vhs-review "path/to/capture.mkv"`
with the default sampling and mod 2 alignment. Compare **Crop & tilt**
with the Leigh 01 table above. The synthetic tests run independently of
that recording. The existing media checks retained aligned bottom crops
of 8 pixels for Jeremiah (whole-clip sampling), 12 for Buffy, and 44 for
Torchwood, where a subtitle limited the raw crop to 45 pixels.

### Gray side bars

A side bar can be uniformly dark gray and sit just above the fixed black
cutoff. The side detector also checks the middle 75% of each column for a
median brightness of at most 35 and a 90th-to-10th percentile spread of
at most 12, on the decoded 0–255 scale. It looks for a sustained transition
into picture, with at least four textured or brighter columns out of five.
The extra crop needs agreement within three pixels of the median candidate
depth in at least five frames and 60% of the usable measurements. If that
fails, the detector checks whether the same number of measurements fit
within one 12-pixel range, which can occur when a soft transition shifts
the measured boundary. The cropper uses the shallowest agreeing depth.
The existing black and noise
measurements still cover thin or irregular capture borders.

### Letterboxed episodes with full-frame inserts

A recording can contain a letterboxed episode and a few full-frame
commercials or menus. If the subtitle check uses every frame equally,
picture detail in a full-frame insert can look like text inside the
episode's black bars. A single such candidate can keep the entire bottom
bar in the output. Bright subtitle lines can also resemble the start of
the picture, making the episode layout appear less consistent.

Subtitle caps use the dominant layout when at least 10 sampled frames can
be confidently classified and at least 80% of those frames agree. The
layout check compares measured top and bottom black-bar depths with the
recurring insets. Both must be within 12 pixels and at least one edge must
show a broad bright region to count as a match. A broad bright region
alone can be a line of subtitles. An outlier needs a matte depth below
the recurring inset by more than half the inset or 32 pixels, whichever
is smaller. This catches full-frame inserts such as commercials. Dark or
ambiguous frames don't vote and can still contribute a subtitle cap. A
rare genuine subtitle in the main layout can still set the limit. The
report counts frames excluded from subtitle protection. The resulting
crop is a fixed rectangle across the recording, so commercials left in
the file can lose picture where they fill the episode's black-bar area.
Commercial segment removal is a separate editing step.

In *The West Wing: Stirred*, 50 of 52 confidently classified samples
matched the episode layout. One of the two excluded samples came from
full-frame material and had held the bottom crop at zero. After the
layout check excluded it, a subtitle in the episode set the bottom
limit, and the aligned crop removed 48 pixels from the bottom.

## Current design: independent frame measurements

The detector measures each frame independently and combines the observations
across the clip. It compares neighboring scanlines within a frame for tilt
evidence. An isolated tiny mark that would reduce the crop can trigger a
targeted check of up to two frames on either side. Marks near a recognizable
glyph keep their protection. A failed or unavailable check is conservative.
The video adapter limits these checks to eight per clip. General motion and
scanline stability still use independent frame measurements.
In mattes up to 12 px deep, an ordinary bright component that crosses into
the matte by just one row needs a nearby, similarly sized glyph candidate
before it can limit the crop. This reduces false caps from picture detail
at the boundary while preserving grouped text.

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
