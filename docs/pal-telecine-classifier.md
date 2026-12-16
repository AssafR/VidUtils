# PAL VHS cadence and telecine classifier

Analyze PAL VHS captures without a reference copy. Automatically find useful moving shots, measure field cadence, and report what the capture supports. The result should guide a later restoration step. The analyzer reads the source and emits diagnostics.

Start with one real capture suspected of containing telecine or standards conversion. Treat it as an investigation sample with an unknown label. Record the file path locally, any known broadcast or capture details, and whether the available file preserves the original fields. Do the first analysis on an interlaced capture when available. Keep any existing 50p derivative for comparison.

## Classification contract

Report cadence per window and per segment, with a file-level summary when justified. Keep observed cadence separate from inferred production history.

| Result | Meaning |
|---|---|
| Telecine/conversion evidence | Repeated-field, irregular field-pairing, or blending patterns support a conversion hypothesis. Report the observed pattern and competing explanations. |
| 25p / 2:2-compatible | Motion and field pairing support roughly 25 distinct image instants per second carried in 50 fields. Compatible with 24-to-25 speed-up, native 25p, and other sources with the same observed cadence. |
| True field-rate motion | Moving content supports distinct temporal samples in successive fields, consistent with native interlaced acquisition or other field-rate motion. |
| Other / mixed | Use other for a supported pattern outside those classes. Use mixed when separate segments support different patterns. |
| Inconclusive | Too little motion, too much degradation, inconsistent evidence, or insufficient access to the original field structure. |

An unreferenced 2:2 cadence cannot establish that the original ran at 24 fps. Keep “24-to-25” as an origin hypothesis, with external evidence required to distinguish it from native 25p. Treat a possible prior 3:2 conversion as a hypothesis to test. Avoid assuming that an NTSC cadence survives PAL conversion intact.

## Analysis pipeline

### Interlacing recommendation from a probe trace

The probe defaults to 12 seeded windows of 51 consecutive frames. Each
window supplies up to 50 transitions. Windows are chosen from separate
intervals and measured independently. Both crop variants reuse the same
decoded samples. Use `--windows`, `--window-frames`, and `--seed` to adjust
sampling. Pass `--full-scan` to produce the original sequential traces when
samples are ambiguous or when segment-level coverage matters.

Run `uv run interlacing_recommendation.py path/to/clip-crop-16.csv` on an existing
probe trace. Code can pass the rows from `measure_field_window` directly to
`recommend_interlacing`. The first frame and gaps without usable transition
data do not contribute a pairing vote. The report prints window counts and an
`Interlacing recommendation:` line.

- Consistent within-frame pairing in moving content supports leaving the
  frames as-is. It cannot identify the original production format.
- Consistent pairing across frames supports field matching and reports the
  favored pairing direction.
- Possible field-rate motion calls for deinterlacing review.
- A recurring 3:2-like repeat pattern calls for detelecine review. This
  detection has synthetic validation only.
- Conflicting windows call for segment review. Low-motion or ambiguous traces
  are inconclusive.

The recommendation is heuristic and does not emit an FFmpeg filter.

1. **Inspect the input.** Report frame dimensions, timestamps, nominal frame rate, interlace and field-order flags, and decode discontinuities. Treat flags as hints. Evaluate both field orders when practical. Keep a trace from each observation back to the source frame and field.
2. **Select moving shots automatically.** Use classical CV on a downsampled luma view to detect cuts and rank windows within shots by usable motion. Measure motion within the active picture and reject or downweight cuts, fades, black, snow, unstable tracking, and static windows. Inspect several separated windows so one edit or noisy shot cannot decide the file label.
3. **Measure the fields.** Preserve the original field samples and their order. Compare same-parity fields for repeated content and score alternative opposite-parity pairings for combing in moving regions. Account for the vertical offset between field parities. Plot scores over time and test candidate patterns for repetition and phase stability within shots. Compare with flat areas or a local noise estimate so VHS noise and jitter do not dominate the scores. Treat suspected blending as a separate observation to investigate. A repeated field and a blended field imply different restoration options.
4. **Summarize evidence.** Report analyzed and skipped intervals, motion scores, suspected field order, strongest cadence and phase, and where the pattern holds or breaks. Save plots and a small set of timestamped diagnostic images. Mark ambiguous intervals explicitly. Aggregate across segments without forcing a single file label.
5. **Suggest the next processing experiment.** For stable 2:2, test field matching or weaving with the inferred pairing. For field-rate motion, keep 50p deinterlacing as the comparison path. When a reversible repeated-field pattern is supported, test targeted field matching and cadence recovery. Blending, mixed cadence, and inconclusive results call for segment review before choosing a treatment.

## Reuse across video projects

Inspect the existing frame iterator and decoder, seeking and timestamp utilities, cut detection and frame comparison from stream synchronization, and black/snow metrics from VHS trimming. Identify concrete files and symbols before proposing new utilities. Extend shared APIs only where needed, especially to expose original field samples and source timestamps. Cadence tests should be callable from Python, with a thin CLI for running the same analysis on local clips.

Use an optional active-picture crop so the VHS head-switching band and unstable edges do not dominate motion and cadence metrics. If an automatic head-switching-band detector is developed, keep it reusable by both the classifier and the trimming workflow. The first experiment can use an operator-supplied bottom crop and compare scores with and without it.

## First experiment

- Run an evidence report on the suspected capture. Start with several moving shots distributed through the recording. Show which windows were selected and why. Inspect the score traces and fields around the strongest suspected cadence.
- Use small labeled controls to sanity-check the measurements. Include a known 25p source carried as 2:2 and a known field-rate source. If testing a specific conversion hypothesis, add a sample generated by that known conversion and document the process. Keep the suspected VHS clip separate from controls used to tune thresholds.
- Check whether the conclusion survives changing the crop and testing the other field order. Report disagreements between windows. An inconclusive diagnosis with reproducible evidence is a valid outcome for the first run.

The reports break down inconclusive windows by reason. Fewer than 12
comparisons clearing the motion floor counts as too little motion.
Windows with enough motion that fail all cadence tests count as motion
without a clear pattern. The delivery planner can sample up to three extra
rounds at new locations when all windows abstain or when multiple
treatments have support and the delivery vote has no winner.
Low-motion windows can also trigger retries. An additional window with
enough motion replaces a low-motion window in the vote counts. Windows
with motion but no clear pattern remain in the counts. The CLI batch
totals sum the retained window votes across analyzed files.

## First Codex pass

Read this brief and inspect the local repositories. Identify reuse by path and symbol, then propose the smallest evidence-producing prototype for the candidate clip. Explain what evidence can distinguish the plausible cadence patterns and what the clip alone cannot establish. Review the plan before implementation.
