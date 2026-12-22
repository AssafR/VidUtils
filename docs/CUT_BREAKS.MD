# Reference-image break detection

Use `--reference-order adaptive` to check the historically most-used third of
references first, plus any references that have already produced a cut in this
video. Each finalized cut immediately increments its reference's usage count
in `.locate-breaks-stats.json` beside the video. Concurrent scans wait on the
same sibling `.lock` file before updating the counts. Use `--reference-stats PATH` to share
counts across video directories or to collect counts in exact mode.

Adaptive mode checks the cold tier only when the best hot score exceeds the
acceptance cutoff. This cutoff defaults to `--threshold`. Set
`--hot-accept-threshold` lower to also check the cold tier on borderline hits.
The default `--reference-order exact` picks the lowest MSE across all references.
Adaptive mode can report a different reference and MSE for the same cut.
Use `--profile` to print cumulative function timings for either mode.

Run `uv run deduplicate-references --reference "refs\*.png"` to preview
duplicates before scanning. The default threshold matches the video scanner.
The preview checks all unique pairs. Use the same shift and luminance
settings as the video scan. Each duplicate must match its retained
representative in both directions. The first reference in input order survives.
Add `--delete` to permanently remove the listed duplicates. Pass the scan's
`--reference-stats PATH` to transfer each deleted reference's count to its
survivor. Stop scans sharing these files before running the deletion.

`locate_breaks.py` searches a video for frames that look sufficiently similar
to one or more reference images. It reports candidate timestamps and similarity
scores; it does **not** cut, trim, or write any media.

The first sampled match opens a 30-second window by default. The last match
in that window is reported, and searching resumes after the configured skip
interval from that match. Use `--match-window 0` to keep the first hit.
If a cut would leave less than 30 seconds before the end of the file, the
scanner omits that cut so the previous block continues through EOF. A tail
of exactly 30 seconds is kept. This uses the file's duration even when
`--stop-at` limits the scan.

## Quick start

By default, matching reads the decoded Y (luma) plane directly from supported
8-bit planar YUV frames. Limited-range luma is expanded to full-range grayscale
before resizing the central crop. Use `--use-bgr` to reproduce the original
BGR-derived grayscale scores. Unsupported pixel formats use that path
automatically. Both BGR paths reuse one PyAV `VideoReformatter` per scan to
avoid setting up the conversion context for every frame. Direct luma and
BGR-derived scores can differ slightly near the match threshold.

```powershell
uv run locate-breaks "G:\Manual Recordings\Manual Recordings\בודקת_20261024_01300520.mkv" `
  --reference "C:\Users\Assaf\Pictures\vlcsnap-2026-10-24-11h55m04s824.png" `
  --skip-ahead 25:30 `
  --max-matches 3
```

The scan also writes `בודקת_20261024_01300520.cuts.txt` in the **same directory
as the source video**. Each match is written as it is found, and the file is
flushed after each timestamp, so results are available while the scan is still
running. It contains one `HH:MM:SS.sss` timestamp per line, rounded to the
nearest millisecond, with no header.

`--skip-ahead` is required. Durations may be given as seconds, `MM:SS`, or
`HH:MM:SS`; for example, `25:30` means 25 minutes and 30 seconds. A reference
may be supplied more than once:

```powershell
uv run locate-breaks input.mkv `
  --reference first.png --reference second.png `
  --skip-ahead 25:30 --start-at 1 --threshold 100
uv run locate-breaks input.mkv `
  --reference first.png --skip-ahead 25:30 --use-bgr --cuts-file custom-list.txt
```

The command-line options are:

| Option | Default | Meaning |
|---|---:|---|
| `video` | Required | Video to scan. |
| `--reference` | Required; repeatable | Image file to compare with video frames. A frame can match any supplied reference. |
| `--skip-ahead` | Required | Minimum interval after a match before comparisons resume. |
| `--threshold` | `200` | Maximum grayscale MSE for a match. Smaller values require a closer match. |
| `--sample-interval` | `0.1` seconds | Minimum time between frame comparisons. |
| `--use-bgr` | Off | Use BGR-derived grayscale with a converter shared across frames. |
| `--max-pixel-shift` | `0` | Optional shift tolerance. With value `3`, compare every reference at all 16 non-negative vertical/horizontal offsets from `0` through `3`. |
| `--start-at` | `0` | Earliest stream-relative timestamp to search. For example, `--start-at 1` ignores frames before `00:00:01`. |
| `--max-matches` | No limit | Stop after this many matches. |
| `--overwrite` | Off | Allow replacing an existing `.cuts.txt` file. Without this option, the script stops with an error rather than overwriting it. |
| `--cuts-file` | `{video-stem}.cuts.txt` beside the video | Write the cut points to this specific path instead. |

The result includes the timestamp in `HH:MM:SS.ss`, the interval length from
the previous cut in `HH:MM:SS`, the timestamp in seconds, the MSE score, and
the matching reference path. For the first match, the interval length is
measured from `00:00:00`. If no match is found, the script prints
`No matching frames found.` The `.cuts.txt` file is still created and is empty
when there are no matches.

The `.cuts.txt` format is deliberately simple for the later cut-generation
workflow: each line is a timestamp formatted as `HH:MM:SS.sss` (for example,
`00:29:05.840`), rounded to the nearest millisecond. It contains only
timestamps, in scan order, with no match index, reference path, score, or
header. The output path is formed from the source video's stem with the
`.cuts.txt` suffix; an existing file is left untouched unless `--overwrite`
is specified.

## Cutting blocks with `cut_video_blocks.py`

Use the source video and its matching `.cuts.txt` file to stream-copy blocks
from the start of the video, through each cut point, to the end:

```powershell
uv run cut-video-blocks "G:\Manual Recordings\Manual Recordings\בודקת_20261024_01300520.mkv"
uv run cut-video-blocks input.mkv --safety 2.5
uv run cut-video-blocks input.mkv --safety 00:00:02.500 --dry-run
```

For example, if `input.cuts.txt` contains only `0:42`, the requested ranges
are `00:00–00:42` for `input_00.mkv` and `00:42–EOF` for `input_01.mkv`,
before safety padding and keyframe alignment. If the list starts with
`00:00`, that entry serves as the starting boundary and creates no extra block.

For the representative recording, the normal command is:

```powershell
uv run cut-video-blocks `
  "G:\Manual Recordings\Manual Recordings\בודקת_20261024_01300520.mkv"
```

This automatically reads:

```text
G:\Manual Recordings\Manual Recordings\בודקת_20261024_01300520.cuts.txt
```

and writes the resulting blocks beside the source video. The output filename
uses the source video's stem, followed by an underscore and a zero-padded
two-digit block number:

```text
בודקת_20261024_01300520_00.mkv
בודקת_20261024_01300520_01.mkv
בודקת_20261024_01300520_02.mkv
```

Numbering starts at `_00`, not `_01`, by default. Use `--start-index 1` when
one-based output names are preferred:

```powershell
uv run cut-video-blocks input.mkv --start-index 1
```

This produces `input_01.mkv`, `input_02.mkv`, and so on. The two-digit padding
is a minimum width, so a source with 100 or more blocks continues as
`_100.mkv`, `_101.mkv`, and so on; numbers are never truncated. The output
extension is always `.mkv`, regardless of the source extension. Existing output
files are protected unless `--overwrite` is supplied.

To add a two-second overlap on both sides of every block, use:

```powershell
uv run cut-video-blocks `
  "G:\Manual Recordings\Manual Recordings\בודקת_20261024_01300520.mkv" `
  --safety 00:00:02
```

For cut points `CUT_1`, `CUT_2`, and `CUT_3`, the ranges are
`00:00 -> CUT_1`, `CUT_1 -> CUT_2`, `CUT_2 -> CUT_3`, and `CUT_3 -> EOF`.
An explicit `00:00` entry is used once. `--safety` extends
both ends of every range: for a margin `S`, adjacent ranges become
`max(0, CUT_i - S) -> CUT_(i+1) + S`, and the final range becomes
`max(0, CUT_3 - S) -> EOF + S`. The default margin is zero. The start is
clamped to zero; if an extended end passes the end of the video, FFmpeg stops
at EOF.

The script creates `{video-stem}_00.mkv`, `{video-stem}_01.mkv`, etc. beside the
source video. More precisely, block index `N` is formatted as
`{video-stem}_{N:02d}.mkv`; by default this gives `_00`, `_01`, ..., `_09`,
`_10`, and continues with `_100`, `_101`, etc. when necessary. With
`--start-index 1`, the same blocks begin at `_01`. It requires at least one
timestamp, and the timestamps must be strictly increasing. It accepts the
current `HH:MM:SS.sss` timestamp format
and legacy decimal-seconds entries, including UTF-8 files with a BOM.
By default, it finds the cut list at `{video-stem}.cuts.txt` beside the source;
pass `--cuts-file path` to select a different list:

```powershell
uv run cut-video-blocks input.mkv --cuts-file custom-list.txt
```

Both scripts call the shared `default_cuts_file_path` helper from
`locate_breaks.py`, so their automatically derived filename stays consistent.

`--dry-run` prints every FFmpeg command without running it. Existing block
outputs are protected by default; pass `--overwrite` to replace them. The
script checks all output names before starting so a collision does not leave a
partially processed set. During an actual cut, each block is announced using
`HH:MM:SS` boundaries, followed by a flushed `Current output:` line naming the
destination file that FFmpeg is processing. This makes the active output
visible even while FFmpeg emits repeated input-file diagnostics.

### Stream-copy and stabilization behavior

Block cutting uses stream-copy (no re-encoding), matching `trim_padding.py`.
This is fast and avoids another lossy encoding, but `-ss` with stream-copy is
keyframe-based. Before building commands, the script reads the video
keyframes once and expands each block start backward and each block end
forward to the surrounding keyframes. This preserves content but can make
neighboring output blocks overlap by a few frames. The safety margin adds
additional deliberate overlap; neither mechanism makes stream-copy cuts
frame-accurate.

**Blocks starting at 00:00 read from the beginning of the input.**
The cutter omits input `-ss` when the seek would be zero, including when
preroll for a later block reaches the beginning. It still limits the
block to its requested duration. An explicit `-ss 0` can trigger FFmpeg's
seek path even though the requested position is the start of the file.
On the China Beach MPEG-2 MKV, a 10-second copy with `-ss 0` reported two
backward decode timestamp (DTS) warnings. The same copy with that option
removed produced neither warning. This also applies when
`--no-dts-preroll` is specified.

For MPEG-2 video in MKV, cuts after time zero use up to 3 seconds of input
preroll. The output trim is requested 480 ms before the aligned start, with
the duration extended to keep the requested end. This gives FFmpeg earlier
packets to reconstruct decode timestamps (DTS). The actual stream-copy
start depends on keyframe placement. Use `--no-dts-preroll` to disable it.

On short samples from Angel 11 blocks 2 and 3, seeking directly reproduced
two backward-DTS warnings. Preroll with the 480 ms lead eliminated both
warnings and preserved the intended opening video frame. Packet checks
found no backward or repeated DTS in either stream. Audio and video had
the same timestamp shift relative to the source, with 480 ms of audio
before the first video frame. These results are specific to those samples.

Each FFmpeg command also applies the triage-remux structure used by the
attached `scripts/fix_video_file.ps1` workflow: regenerate missing timestamps with
`-fflags +genpts`, tolerate decode errors during demux with
`-err_detect ignore_err`, use larger probe/analyze limits, preserve all
streams, metadata, and chapters, copy streams without re-encoding, start
timestamps at zero, and disable the interleave-delta limit. For AAC audio in
transport-stream-like inputs, the command also applies
`aac_adtstoasc`. Outputs are Matroska (`.mkv`) for consistent packaging. This
script performs the remux as part of each cut; it does not run the attached
PowerShell workflow's separate post-remux verification pass.

## Reuse-first architecture

Reusing the existing VidUtils implementation is a primary design constraint
for this script. It adds only the missing repeated, time-based search
orchestration; it does **not** introduce a second image loader, image-similarity
metric, or timestamp formatter.

| Existing code reused | Responsibility in `locate_breaks.py` |
|---|---|
| [`save_frame_from_file.py`](../src/vidutils/trimming/save_frame_from_file.py): `_load_reference_bgr` | Loads each reference once into the BGR representation expected by the existing matcher. |
| [`utils.py`](../src/vidutils/core/utils.py): `calculate_mse_between_frames` | Performs the established grayscale, center-cropped, resized MSE comparison. |
| [`utils.py`](../src/vidutils/core/utils.py): `EtaTqdm` | Supplies the project's shared progress-bar behavior, including ETA postfixes for both iterator-driven and manually updated scans. |
| [`trim_padding.py`](../src/vidutils/trimming/trim_padding.py): `format_hms` | Formats stream-relative seconds for readable output. |
| PyAV, already used by the video-processing code | Opens the first video stream, provides frame PTS and time base, decodes frames, and seeks to keyframes after matches. |

The feature-specific code is limited to scheduling comparisons, applying the
threshold across one or more references, recording the first matching sample,
and setting the next search boundary. This keeps the comparison behavior
consistent with the existing reference-frame workflow and keeps the timestamp
display consistent with `trim_padding.py`.

The image loader is currently a private helper (its name begins with `_`), but
is deliberately reused rather than copied so reference loading remains
consistent. PyAV timestamps are used instead of frame-number conversion: the
scan does not assume a constant frame rate, call FFmpeg, or perform a cut.

## How image comparison works

`calculate_mse_between_frames(video_frame_bgr, reference_bgr)` performs these
steps:

1. Convert both BGR images to an OpenCV grayscale/luma-like channel with
   `cv2.COLOR_BGR2GRAY`. This is approximately the Y channel of full-range
   BT.601 YUV (`0.114 B + 0.587 G + 0.299 R`), but it is not guaranteed to be
   bit-for-bit identical to every YUV conversion because coefficients,
   range conventions, and rounding can differ.
2. Resize the video frame to the reference image's width and height if their
   dimensions differ.
3. Keep the centered half of each image in both dimensions (the middle 50% of
   the width and height). This makes the comparison less sensitive to content
   near the outer edges.
4. Resize both center crops to `64 x 64` pixels.
5. Calculate the mean squared difference between corresponding 8-bit grayscale
   pixels:

   ```text
   MSE = mean((reference_pixel - video_pixel) ** 2)
   ```

The score is not normalized to the range 0-1. Lower is more similar; an exact
match scores 0. The configured threshold is inclusive: `distance <= threshold`
counts as a match. The default threshold of 200 is specific to this workflow
and is not a universal similarity boundary. The existing dissimilar-frame
helper uses a different default (1000), so do not assume that default applies
to this script.

This is therefore a spatial comparison of a grayscale/luma-like channel, not
an exact YUV-Y comparison. U/V chroma channels are not currently compared, so
frames with similar luminance structure but different colors can receive a
low MSE. The current comparison also includes the center crop and `64 x 64`
resizing described above.

### Optional pixel-shift tolerance

The default comparison uses the reference image at its original alignment.
For unstable or slightly misregistered frames, `--max-pixel-shift N` enables an
additional comparison mode. The reference image is shifted vertically and
horizontally by every independent integer offset in the inclusive range
`0..N`, and the lowest resulting MSE is used:

```text
(vertical_shift, horizontal_shift)
    in {0, 1, ..., N} x {0, 1, ..., N}
```

For example:

```powershell
uv run locate-breaks input.mkv `
  --reference reference.png `
  --skip-ahead 25:30 `
  --max-pixel-shift 3
```

With `--max-pixel-shift 3`, all 16 combinations are tested: `(0,0)` through
`(3,3)`, including combinations such as `(1,3)` and `(3,1)`, not only equal
vertical/horizontal shifts. The default is `0`, which preserves the original
single-comparison behavior. The shift is applied to the reference image
(`IMG_2`) using array roll semantics; because the existing comparison then
uses the centered crop, offsets of this small size do not introduce relevant
edge-wrap pixels into the compared region.

This option improves tolerance for small alignment instability, but it also
increases comparison work by `(N + 1)²` per reference and can lower the
minimum MSE for accidental near-matches. It should therefore be enabled only
when the source exhibits this type of instability, and its threshold should
be validated against representative false-match frames.

At each sampled video frame, every reference is compared. If more than one
reference is below the threshold, the script records the reference with the
lowest MSE for that timestamp.

This is a pixel-level visual comparison, not semantic image recognition. It
does not account for crop or perspective changes, align objects, compare color,
or learn which details matter. Resizing can also distort aspect ratio when the
input and reference dimensions differ.

## How frames and timestamps are read

The script opens the video with PyAV and selects `container.streams.video[0]`.
It decodes sequentially from the beginning until a match is found. After each
match, it seeks toward the next eligible timestamp and starts decoding again
from the keyframe selected by PyAV. Each decoded frame is converted to a BGR
NumPy array with `frame.to_ndarray(format="bgr24")` only when it is due for
comparison.

For a frame with a presentation timestamp (`pts`), the stream-relative time is:

```text
timestamp_seconds = pts * stream.time_base - origin
origin = (stream.start_time or 0) * stream.time_base
```

Subtracting the stream origin makes the reported time start at the beginning
of the video stream even when the stream's PTS does not start at zero. Frames
without a PTS are ignored. A stream without a time base is rejected because a
reliable timestamp cannot be calculated.

Between matches, the scanner uses time-based PyAV seeks rather than decoding
and comparing every frame across the full skip interval. Seeking is keyframe
based, so PyAV may decode a short preroll from the preceding keyframe to the
requested time; those frames are not compared. Within each search interval,
the sample interval reduces how often frames are converted and compared, but
PyAV still decodes intervening frames to reach each sample. A lower sample
interval can improve the chance of catching a brief match, but does not avoid
decoding those intervening frames.

The scan uses the shared `EtaTqdm` progress-bar class from `utils.py`, also
used by frame-processing and trimming scripts. The compact
bar is labeled `Scanning`, uses a 16-character bar and rounded seconds to avoid
noisy floating-point values, displays percentage to one decimal place, and
shows the current timestamp, match count,
recent cut point, its interval length, and ETA during the initial scan when a
total is available. The
displayed progress and total are rounded to whole seconds and the current value
is zero-padded to the total's digit width. Postfix timestamps are formatted as
`HH:MM:SS`. The `cut` postfix is updated when a
match is found, then retained while the next search is underway so the most
recently found cut point remains visible. The `length` postfix reports the
elapsed interval from the preceding cut (or from the start for the first cut)
and is retained together with `cut`. The `skip` value shows the upcoming seek
target, and the progress advances to it without treating skipped media time as
decoded work. If PyAV must decode frames between the preceding
keyframe and the target, a `seeking` timestamp advances in the postfix while
the percentage stays at the requested skip boundary, distinguishing preroll
from a frozen scan. The progress bar's refresh counters are reset at a jump so
updates continue promptly after seeking. Because skipped media time is not
decoded work, `EtaTqdm` suppresses ETA after the first jump; the scan rate is
not displayed. Its total comes from the video stream duration when available,
otherwise from the container duration. If neither duration is usable, the bar
shows the current media timestamp and elapsed wall time, but cannot show a
percentage or ETA. Reaching the end completes the bar; stopping early at
`--max-matches` leaves it at the timestamp where scanning stopped.

## Search and skip-ahead algorithm

The search maintains two stream-relative times:

- `next_sample_s`: the earliest time at which the next frame comparison is due;
- `next_search_s`: the earliest time at which searching is allowed to resume
  after a match.

Both values initially use `--start-at`. The default is `00:00:00`; passing
`--start-at 1` starts the first search at `00:00:01` and prevents an early
match before that point. This changes only the first searchable point; later
search boundaries are still calculated from each reported match plus
`--skip-ahead`.

For each decoded frame with a valid PTS:

1. Convert its PTS to stream-relative seconds.
2. Ignore it if it is earlier than either `next_sample_s` or `next_search_s`.
3. Compare it against each reference image.
4. If no reference is within the threshold, set the next sample time to this
   frame's time plus `--sample-interval`.
5. If at least one reference matches, report the lowest-distance reference at
   this frame. Unless the match limit has been reached, set the next search
   time to `match_time + --skip-ahead` and resume comparisons no earlier than
   that time.

The skip is measured from the **reported match**, not from the end of a
matching scene. On a match, the progress bar immediately advances to the next
search boundary and briefly displays it as `skip`. The scanner then seeks to
that timestamp using PyAV, instead of decoding and comparing every frame
through the skipped interval. As seeking is keyframe-based, PyAV may still
decode frames from the preceding keyframe up to the requested boundary; those
frames are ignored for matching and do not move the progress display backward.
During this preroll, the `seeking` timestamp shows the decoded frame time while
the progress remains at the requested boundary. The script finds the first
threshold-crossing sample after each skip boundary; it does not search for the
best match in a whole interval. A later reported match may occur well after the
boundary if the reference image does not appear immediately; once it appears,
sampling and frame timestamp granularity determine how closely the report
tracks its first frame.

## Similarity threshold and candidate interpretation

A threshold is a tradeoff:

- Lower thresholds require closer visual matches and can skip plausible but
  imperfect matches.
- Higher thresholds accept less-close frames and may report lookalikes earlier
  than a visually exact match.

The script does not require multiple consecutive matching samples or confirm a
match over a time window. A single sampled frame is enough. This is deliberate
for timestamp collection, but it means a reported result is a candidate for
review rather than a guarantee that the image occurrence is a desired cut
point. Compare the reported MSE values, inspect nearby frames when needed, and
adjust `--threshold` or `--sample-interval` for the source.

For the supplied video and reference image, the scan with `--skip-ahead 25:30`,
`--threshold 200`, and `--max-matches 3` reported:

| Candidate | Timestamp | MSE |
|---:|---:|---:|
| 1 | `00:00:10.04` | `182.69` |
| 2 | `00:29:05.84` | `181.43` |
| 3 | `00:57:08.04` | `181.52` |

These are the first samples at or below 200 after each search boundary; the
first match is retained as a possible early cut point, not discarded because
it precedes the later expected points. Separate spot measurements found closer
frames near `00:29:30.7` (MSE approximately 0) and `00:57:33.0` (MSE
approximately 7.6). With a 200 threshold, those later frames are not selected
as the first match in their respective search passes because an earlier
sample already qualifies. This illustrates why threshold choice changes the
reported timestamps.

## Limitations and operational notes

- No video or image output is produced; this tool prints timestamps and writes
  the `.cuts.txt` timestamp list.
- All references are loaded once, then each sampled frame is compared with all
  of them. More references increase per-sample comparison work.
- `--sample-interval` is a target interval, not a promise of an exact sampling
  instant. The first decoded frame at or after the next due time is compared.
- There is no temporal smoothing, match streak, hysteresis, or best-match
  refinement after the first threshold crossing.
- The first video stream is used; other streams are not analyzed.
- An invalid or missing video/reference path, non-positive skip or sample
  interval, invalid MSE threshold, or non-positive match limit is rejected.

The focused tests for duration parsing, skip behavior, and input validation are
in [`tests/test_locate_breaks.py`](../tests/test_locate_breaks.py).

## MSE investigation and calibration data

`investigate_mse.py` collects raw comparison statistics around an expected
occurrence. It is intended to be run repeatedly with different videos and
reference images; by default, every run appends rows to
`mse-investigation.csv`.

For one expected occurrence:

```powershell
uv run investigate-mse `
  "G:\Manual Recordings\Manual Recordings\בודקת.mkv" `
  --reference "C:\Users\Assaf\Pictures\vlcsnap-2026-10-24-13h54m29s591.png" `
  --expected 00:57:35 `
  --window 30 `
  --max-pixel-shift 3 `
  --output mse-investigation.csv
```

The script samples frames from `expected - window` through `expected + window`
and records one row per sampled frame and reference. `--expected` may be
repeated, but each repeated `--reference` must have exactly one corresponding
expected timestamp:

```powershell
uv run investigate-mse input.mkv `
  --reference first.png --expected 00:29:34 `
  --reference second.png --expected 00:57:35 `
  --window 30
```

The CSV contains both full paths and basenames for the source video and
reference image, making each row traceable and allowing an experiment to be
replicated even after the CSV is moved. It also records the expected
timestamp, actual frame timestamp, signed offset from the expected point,
ordinary MSE, shift-tolerant MSE, best vertical/horizontal shift, shift
radius, sampling window, and sample interval. `shifted_mse` uses the same
non-negative H/W shift grid as `locate_breaks.py`, so the collected values
match the production statistic. Use `--overwrite` only to start a new dataset;
otherwise rows are appended and flushed after each row.

The resulting dataset can be used to compare genuine occurrences with hard
negative frames and select a threshold using ROC or precision-recall analysis.
The script does not decide the threshold or alter the production matcher.

## Decision record

The workflow is intentionally split into timestamp discovery and media
generation. `locate_breaks.py` only identifies and records candidate cut
timestamps; `cut_video_blocks.py` consumes that list and creates the blocks.
This allows the timestamps to be reviewed or edited before any output video is
created.

| Decision | Behavior and rationale |
|---|---|
| Reuse existing matching code | Reference loading, grayscale center-cropped MSE, timestamp formatting, and shared progress behavior use existing VidUtils helpers rather than parallel implementations. |
| Use stream-relative PTS | PyAV presentation timestamps and the stream time base determine times; frame-number-to-time conversion is avoided because it assumes a constant frame rate. |
| Keep the first qualifying sample | Each search pass records the first sampled frame matching any reference, rather than searching the whole pass for the lowest MSE. A legitimate early occurrence is retained as a candidate. |
| Skip relative to the reported match | The next search boundary is the match timestamp plus `--skip-ahead`. PyAV seeks toward that boundary; keyframe preroll is ignored for matching. |
| Keep discovery separate from cutting | The finder never cuts or rewrites video. It writes one timestamp per line and flushes after each match so partial results survive an interrupted scan. |
| Use a plain, reusable cuts list | Timestamps are `HH:MM:SS.sss` (milliseconds, no header). The finder protects an existing list unless `--overwrite` is given. |
| Share default list naming | Both scripts call `default_cuts_file_path()` in `locate_breaks.py`. The default is the source video's stem plus `.cuts.txt` in the same directory (for example, `recording.part.mkv` becomes `recording.part.cuts.txt`). `--cuts-file` overrides the path in either script. |
| Cut the full timeline | The cutter starts at zero, splits at each listed timestamp, and writes a final block through EOF. |
| Default to stream-copy and no safety expansion | Blocks are not re-encoded. `--safety` defaults to zero; a positive value expands both ends of each interval and the start is clamped to zero. This deliberately permits overlap but does not provide frame-accurate boundaries. |
| Protect existing files | Existing cut lists and block outputs are not replaced by default. The explicit `--overwrite` option is required to replace them; `--dry-run` lets the block commands be inspected without executing FFmpeg. |
| Stabilize each output during cutting | The cutter incorporates the remux flags described in the appendix below. It does not run the separate post-remux verification stage from `scripts/fix_video_file.ps1`. |

## Appendix: Video stream stabilization logic

`cut_video_blocks.py` applies a triage-remux-style FFmpeg command to every
requested interval, based on `Invoke-TriageRemux` in the attached
`scripts/fix_video_file.ps1`. It combines the seek and duration for the block with
timestamp, probing, stream-mapping, and packaging options. This is intended to
make copied streams more robust when the source has imperfect timestamps,
unknown streams, or transport-stream AAC audio; it does not repair arbitrary
corruption or certify that a file is healthy.

The relevant command options and their roles are:

| Option | Purpose |
|---|---|
| `-fflags +genpts` | Generate presentation timestamps when they are missing. |
| `-err_detect ignore_err` | Tell FFmpeg to tolerate certain decoding errors while processing; this is not a guarantee that damaged packets can be recovered. |
| `-probesize 100M -analyzeduration 100M` | Give FFmpeg larger limits for probing input data and analyzing streams. |
| `-ignore_unknown -copy_unknown` | Permit unknown stream types to be ignored or copied through rather than requiring the cutter to understand them. |
| `-map 0` | Map all input streams, not only the default video and audio streams. |
| `-map_metadata 0 -map_chapters 0` | Carry over input metadata and chapters. |
| `-c copy` | Copy encoded packets without decoding and re-encoding the selected streams. |
| `-start_at_zero` | Shift output timestamps to start at zero. |
| `-max_interleave_delta 0` | Disable the interleave-delta limit while muxing. |

The cutter writes Matroska (`.mkv`) outputs. For `.ts`, `.m2ts`, `.mts`,
`.trp`, `.tp`, and `.vob` inputs only, it invokes `ffprobe` to inspect the
first audio stream. If that stream is AAC, the FFmpeg command adds
`-bsf:a aac_adtstoasc`, converting AAC from the transport-stream framing to
the form expected by the output container. The filter is not added for other
extensions or codecs. If the required probe fails, the cutter reports an
error rather than silently assuming a codec.

The command uses `-ss` when a seek is needed and `-t` to limit the block,
and `-n` by default
to refuse replacing an output (`-y` is used when `--overwrite` is set).
Because `-c copy` does not re-encode frames, seeking and segment boundaries
remain constrained by packet/keyframe placement and can include nearby media
outside the requested interval. The optional safety margin creates intentional
overlap; it is not a substitute for frame-accurate re-encoding. Unlike the
PowerShell stabilizer, this script does not perform a separate verification
pass after writing each block.
