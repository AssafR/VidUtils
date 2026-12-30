# How the VHS planner chooses FPS and preserves sync

`vhs-review` and `vhs-convert` share the same delivery planner. It makes two
separate decisions. The source **picture rate** determines the expected rate
shown in the explanation and filename. The decoded **presentation timestamps**
determine when the encoder should display each output picture. Check both when
a recording seems to jump or drift.

## When do rates disagree?

[The cadence sampler](../src/vidutils/vhs/pal_cadence_probe.py) starts with the
**nominal rate** used to schedule frame seeks. For MKV and most other files
this is OpenCV's `CAP_PROP_FPS`. For transport streams the
[frame grid](../src/vidutils/core/video_sampling.py) uses PyAV's
`stream.average_rate`, falling back to `stream.base_rate`.

After cadence sampling, [the planner](../src/vidutils/vhs/vhs_ffmpeg_plan.py)
calls `presentation_fps(path, nominal)`. It compares the nominal rate with
PyAV's `stream.guessed_rate`, FFmpeg's estimate for the first video stream.
**Any numerical difference between two positive rates triggers a timestamp
check.** Agreement skips that extra decode. FFprobe's `avg_frame_rate` and
`r_frame_rate` can help explain a disagreement, but the planner reads the
values through the libraries above. Neither FFprobe field automatically wins.

The original seek grid stays in use for sampling and cadence trace indices.
Only the delivery rate estimate changes. A 720×480 raster, an NTSC filename
or an interlace flag alone cannot establish picture rate.

## How timestamps decide

1. Decode up to the **first 91 pictures** in presentation order. For each
   usable picture, convert its presentation timestamp to seconds with
   `time = PTS × time_base`. Ignore missing timestamps or time bases. Require
   at least 12 usable timestamps.
2. Subtract consecutive times. Find the median interval, then keep intervals
   within **1.01 ms** of that median, including the boundary. This accommodates
   a millisecond clock alternating between 33 and 34 ms while rejecting a
   short opening interval or an isolated dropout.
3. Require **at least 80%** of all measured intervals to survive. Average
   those intervals to get `T` in seconds per picture. The measured picture
   rate is `1 / T`. Average the intervals before taking the reciprocal.
4. For each candidate rate `f`, compute `abs(T × f − 1)`. This measures how
   far the observed interval is from the interval that rate predicts.
   If **every retained interval** matches the guessed rate's period within
   one nanosecond (to allow for floating-point rounding), use that rate even
   for a small disagreement.
5. For rounded timestamps, take the longest continuous stretch between
   rejected intervals. With at least 12 pictures, compare each timestamp
   with its predicted time at each candidate rate. Compute the spread
   (maximum minus minimum) of those differences so the starting offset
   cancels out. Prefer the guessed rate if its spread fits within one
   timestamp tick and the nominal rate's spread exceeds one tick.
6. Otherwise switch only if the guessed rate's mean interval error is
   **below 0.5%** and the nominal rate's error is **above 0.5%**.
   Use the supported rate itself, preserving values like `30000/1001`.

The planner keeps the nominal rate if the probe fails, the alternative is
missing, the sample is too short or irregular, or neither candidate clearly
wins. For example, over 90 intervals, 30 fps predicts 3.000 seconds while
`30000/1001` predicts 3.003 seconds. A millisecond clock can distinguish
those two rates even when the individual intervals alternate between
33 and 34 ms. A shorter sample may fit both rates.
If the nominal rate is unavailable, the planner leaves it unknown. Supplying
an existing cadence trace bypasses rate sampling and gives the generic
`_field_rate` suffix for one-frame-per-field output.

This is a short check of the opening. Matching metadata can still be wrong,
and a tape can change cadence later. Check several sections of a mixed or
damaged recording, preferably after splitting it into stable runs.

## Worked example: 25.000901 fps in the MP4, 25 fps on the clock

On Tape 05, OpenCV reported `693350/27733` fps. Doubling that average gave
the filename suffix `50.002p`. FFmpeg estimated 25 fps and all 90 opening
intervals measured exactly 3,600 ticks on a 90,000 Hz clock (40 ms).
The planner therefore uses 25 fps and names the field-rate output
`_CUSTOMER_50p.mkv`.

## Worked example: 31 fps in the header, 29.97 fps on the clock

On Tape 28, NTSC part 006, OpenCV reported 31 fps and PyAV guessed
`30000/1001`. The first presentation times were 0, 2, 35, 68, 102 and 135 ms.
The 2 ms interval skewed the opening average. The first 90 intervals included
one 2 ms interval, 57 of 33 ms and 32 of 34 ms.

| Check | Result |
| --- | --- |
| Median and retained intervals | 33 ms, 89 of 90 (98.9%) |
| Mean retained interval | `(57 × 33 + 32 × 34) / 89 = 33.35955 ms` |
| Measured picture rate | `1000 / 33.35955 ≈ 29.9764 fps` |
| Error at 31 fps | 3.415% |
| Error at 30000/1001 fps | 0.021% |
| Selected picture rate | `30000/1001 ≈ 29.970 fps` |

An interlaced picture contains two fields. With verified field-rate motion,
`bwdif=mode=send_field` produces one progressive picture per field. The
planner doubles the selected **picture** rate once, then rounds the label
to three decimals and removes trailing zeros.

| Source pictures/s | Expected field-rate output | Generated MKV suffix |
| --- | --- | --- |
| 25 | 50p | `_CUSTOMER_50p.mkv` |
| 30000/1001 | 60000/1001 ≈ 59.94p | `_CUSTOMER_59.94p.mkv` |

The old `62p` label came from doubling 31. The label does not set the
encoder speed. Keeping frames or using single-rate deinterlacing does not
double the rate. Review motion separately to decide whether to deinterlace.

## Why a correct filename can still accompany a sync problem

The same capture had two 67 ms picture intervals around 04:31. A delivery
encode can round field times onto a fixed grid or drop pictures near such a
gap. That can change the offset between motion and sound partway through
the file. Applying one global audio delay would also change the sections
that were already aligned.

For one-frame-per-field delivery the generated FFmpeg command includes:

```text
-fps_mode:v passthrough -enc_time_base:v filter
```

The first option passes the filter's presentation times through to the
encoder. The second uses the filter's time base so the second field can
land halfway between two input picture times. The planner does not force
a constant rate with `-r`. Use an FFmpeg build that accepts both options.
These options affect the delivery encode. The preview uses FFplay, and the
splitter copies compressed video.

## How to check a recording

Inspect the two reported rates and the first four seconds of decoded
timestamps. Run these commands in PowerShell with FFprobe on PATH:

```powershell
ffprobe -v error -select_streams v:0 -show_entries stream=avg_frame_rate,r_frame_rate,time_base -of default=nw=1 "capture.mkv"
ffprobe -v error -select_streams v:0 -read_intervals "%+4" -show_entries frame=best_effort_timestamp_time -of csv=p=0 "capture.mkv"
```

Subtract adjacent timestamps in seconds. A steady 40 ms interval corresponds
to 25 pictures/s. Alternating 33 and 34 ms is consistent with 29.97 or 30.
For a later check, replace `%+4` with `270%+5` to request five seconds near
04:30. A seek can start at an earlier keyframe.

For sync, compare the same identifiable motion and sound in the source and
delivery before and after a suspected gap, and again near the end. A constant
offset, a sudden step and steadily increasing drift call for different fixes.
Track end times alone can mislead when audio continues after the last picture.

For the Tape 28 verification encode, the first 75,629 field timestamps
matched the 37,815 source picture times and the midpoints between consecutive
pictures within 0.5 ms. The final field has no following picture to define
a midpoint. Audio waveform checks at seven positions were within 1 ms of
the source. This checks whether the conversion preserved the source timing.
It cannot establish whether the original recording already had a lip-sync error.
