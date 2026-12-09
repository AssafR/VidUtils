# Reusing crop area detection

The detector measures black borders, capture noise, and bottom-edge tilt in
original decoded pixels. It returns a crop recommendation and diagnostics.
Callers decide whether and how to apply the crop.

| Module | Responsibility |
|---|---|
| `crop_edge_measurement.py` | Measure four independent edges on one decoded frame. |
| `crop_area_detection.py` | Combine observations across frames and apply subtitle constraints to recommend a crop. |
| `crop_subtitles.py` | Identify subtitle foreground in mattes and near shallow tilt bands. These heuristics are internal to the detector. |
| `crop_video.py` | Decode a file and run seeded sampling or a sequential scan. The frame-index sampler is also usable on its own. |
| `crop_previews.py` | Render yellow crop shading or picture/crop outlines on an original frame. |

Existing imports from `crop_area_detection` continue to work.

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

The deterministic synthetic cases in `tests/test_crop_area_detection.py` are
kept as executable fixtures with their expected depths. They cover asymmetric
borders, intermittent tracking damage, uneven field depths, and glyphs that
overlap a tilt band. Run them and the media fixture checks with
`python -m pytest -q tests/test_crop_area_detection.py`.
