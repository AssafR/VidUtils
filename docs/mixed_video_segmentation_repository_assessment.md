# Mixed video segmentation repository assessment

Inspected 2026-12-30 at `c7a7c89b7b767fdfcabffc38d6e30a9127c06276` before implementation. Paths below are repository-relative. The inventory describes that revision. New names in the design and plan are proposals.

## 1. Architecture and workflow

`pyproject.toml` defines a setuptools src layout (Python 3.13, av >=17, pytest testpaths tests). Its project.scripts maps vhs-convert, vhs-review, vhs-ffmpeg-plan, crop-plan, probe-video, trim-padding and cut-video-blocks into vidutils.cli. Only vidutils and subpackages are included. Use the package CLI, avoiding another legacy launcher under src/utils. Planning notes already live in docs, e.g. `docs/crop-area-detection-handoff.md`.

`src/vidutils/cli/vhs_convert.py` main uses argparse, wildcard expansion, explicit overrides and a batch summary. `src/vidutils/vhs/vhs_convert.py` _sources and _convert_one resolve paths, show tqdm on stderr, print the plan and preview, respect dry run and existing files, then propagate FFmpeg status. `src/vidutils/vhs/vhs_ffmpeg_plan.py` analyze_video combines sampled cadence, crop and audio evidence or a cadence trace. plan_delivery produces one DeliveryPlan for the source. Even mixed_delivery_treatment resolves competing votes into one treatment or review. Configuration lives in arguments, dataclasses and filter defaults. No mixed-run manifest, reusable full-frame clock cache or per-run profile registry was found.

## 2. Inventory at inspection

All module paths in this table are relative to `src/vidutils/`.

| Responsibility | Module and symbol | Observed behavior | Decision |
|---|---|---|---|
| Execution and naming | vhs/vhs_ffmpeg_plan.py build_encode_command, customer_output_path, format_powershell_command and vhs/vhs_convert.py _convert_one | argv, -n, optional audio, single _CUSTOMER suffix using source fps, subprocess.run | Reuse indexed naming conventions and collision protection. Splitting requires a decoded writer. |
| FFprobe | breaks/cut_video_blocks.py read_video_duration, read_video_keyframes, read_stream_codec and cli/cut_video_blocks.py main | PATH discovery, metadata and keyframes only, Popen with temporary stderr for streamed CSV | Follow stderr pattern. Use existing PyAV dependency for decoded dimensions and output checks. No general probe executor to extend. |
| Cuts and timestamp repair | breaks/cut_video_blocks.py build_ffmpeg_command, trimming/trim_padding.py find_keyframe_bounds, build_ffmpeg_command, _run_ffmpeg | Seek and copy with preroll or +genpts and negative timestamp handling. seek_s is unused in the trim builder. | Retain for existing callers. Neither isolates decoded indices nor rebuilds a field clock. |
| Decode | core/vidfile_iterator.py FileFrameIterator.get_frame_iterator, decode_all_packets_with_flush and core/video_sampling.py read_video_window, nominal_frame_grid | Packet decoding and flush, but the flush helper prints and catches errors. Sample windows seek, skip missing PTS and corrupt frames. Rate grid estimates counts. | Extend video_sampling with strict sequential decoding using packet.decode including drain. Keep every returned frame. |
| Inspection | trimming/inspect_trim_boundary.py _read_frame_records, episode/video_probes.py scan_transitions, core/utils.py get_frames_estimate | PTS-bounded image records, visual transition probes and OpenCV count estimate respectively | Avoid bounded sampling and count estimates for exact cuts. |
| Cadence | vhs/pal_cadence_probe.py sample_luma_windows and vhs/interlacing_recommendation.py recommend_interlacing | Window and field evidence supports treatment decisions | Keep available for review. Missing decoded raster run detector and timing policy. |
| Crop | crop/crop_video.py analyze_video_frames, crop/crop_plan.py plan_crop, CropInsets, CropPlan.ffmpeg_filter | Sampled or full image analysis, aligned edge restoration and exact crop expression | Leave insets and filter for separate downstream conversion. A single sampled crop could exceed 480 lines. |
| Profiles | vhs/vhs_ffmpeg_plan.py VideoParameters, build_video_parameters, build_encode_command | send_field BWDIF with auto parity and all frames, NVENC p7 hq VBR zero bitrate, HEVC main CQ 25 by default | Reuse via vhs-convert after splitting, only on user request. |
| Audio | audio/audio_channel_analysis.py analyze_audio, read_stereo_window, AudioAnalysis and vhs/vhs_ffmpeg_plan.py build_encode_command | Samples relative to audio origin. mono_right pans channel 1 and normalizes to AAC 80k 48 kHz. Copy also possible. | Retain original channels in split files. Leave normalization to downstream processing. |
| CLI and reporting | cli/probe_video.py main, cli/vhs_convert.py main, vhs/vhs_review_app.py preview | JSON stdout, textual batch status and FFplay subprocess respectively | Follow CLI conventions, add JSON with timing, commands and completion status. Preview assumes a file input. |
| Tests | `tests/test_vhs_convert.py` stub_analysis and test_cli_reports_then_runs_exact_shared_plan, `tests/test_vhs_ffmpeg_plan.py` crop | pytest monkeypatch, tmp_path, capsys and constructed crop evidence | Extend command regression coverage and add generated media tests. |

## 3. Compatibility and decisions

Scope after clarification is cut only. Close the file on every decoded size change, even when the previous size returns after just one frame. Each file is an independent input to vhs-review, vhs-ffmpeg-plan or vhs-convert. Their single-raster crop, treatment, preset, aspect, audio and quality settings can then be used unchanged. No automatic standard switching, cadence assignment, crop, deinterlace, normalization or concatenation. Keep original picture order, source clock differences and channel content. Use lossless FFV1 Matroska plus PCM as edit intermediates. This trades disk space for arbitrary non-keyframe cuts and avoids another lossy generation. No shared configuration change. Preserve batch, review, trim and copy behavior.

## 4. Feasibility and verification

The code establishes that existing cuts seek and copy and that the installed project targets PyAV. FFmpeg stream copy requires decodable dependencies and a filter counter is local to its graph. Neither keyframe preroll nor global setpts establishes exact decoded boundaries across graph resets. FFV1 support for the source format, timestamp rounding and sync on the actual tapes need validation. Customer observations are supplied targets. All open questions below are **non-blocking** for implementation because synthetic tests and explicit failure paths can bound them before use on tapes.

| Risk | Approach, limitation and test |
|---|---|
| Resolution, damage and reorder | Count first video decoder outputs in presentation order through drain. Split at width or height changes with [start,end) indices. Flag corrupt returns and invalid packets. Unreturned pictures cannot be recovered. Generate changing H.264 headers and B pictures, simulate packet errors. Compare Leigh 28 indices 0,5,278,709,1257 if mounted. |
| Exact extraction and reset | Feed the decoded frame directly to a fresh fixed-size lossless encoder per run and drain each. No seek, CFR or cross-run graph. Decode results and check dimensions, counts and pixel markers including EOF and single pictures. Check field flags separately because metadata can change. |
| Cadence and local timestamps | Record header rate and PTS deltas separately. Never infer 25 from 576 lines. Rebase local timestamps, retain positive intervals and warn on gaps. Missing or reversed times require a flagged estimate or a stop. Explicit nominal repair and field doubling belong to subsequent processing. Test both standards, misleading 959/16, duplicates, backwards jumps and Matroska millisecond rounding. |
| Audio | Use absolute first PTS through next run start, estimate tail and flag unreliable bounds. Split decoded audio blocks at sample offsets on that clock. Compare actual starts and end differences, warn on drift. Test offset stereo, missing audio, tiny runs and damaged clocks. Optional Leigh 16 opening checks nine pictures. |
| Short runs | Keep every run, report anomalies and allow review before writing. Exercise one, five and nine frames. |
| Long recordings and failures | Sequential video and audio cursors with bounded buffering and per-run summaries. FFV1 can consume substantial disk. Test many transitions, Unicode, existing outputs, simulated write failure and cleanup. Validate disk budget and throughput on a longer capture. |

## 5. Proposed integration

Extend `src/vidutils/core/video_sampling.py` with a sequential frame iterator and add `src/vidutils/vhs/mixed_video.py` with scan and split functions taking source paths and optional output directory and prefix. Use the same iterator and boundary logic for both. Add `src/vidutils/cli/vhs_segment.py` main via pyproject.toml. Example after installation:

    vhs-segment "Capture 28.mkv" --dry-run --report scan.json
    vhs-segment "Capture 28.mkv" --output-dir parts

Use argv and dataclasses, human-readable summaries and optional JSON with intervals, timing, diagnostics and completion. Direct PyAV encoding requires no FFmpeg child commands. Reject collisions, publish only closed files from temporary paths beside indexed outputs such as Capture 28_001_720x576.mkv, close Windows handles first and return nonzero on errors. This exposes native frames in the shared package and lets existing CLI and desktop delivery tools operate independently without duplicating their profiles.

## 6. Ordered implementation and acceptance

1. Extend core sampling and implement grouping and timing in mixed_video. Test both rasters, anomalous openings, bad PTS and ambiguous rates in proposed `tests/test_mixed_video.py`.
2. Once boundaries are stable, add lossless writing and original audio slicing. Check generated mixed H.264 marker order, counts, late audio, flush, error cleanup and no overwrite.
3. Register CLI and document in README.md. Exercise JSON dry run and normal invocation with spaced paths, run regressions and compare optional captures. Check independent playback before downstream conversion.

## Decision Summary

Use decoded ordinals, a separate Matroska writer per run and independent downstream VHS delivery. Keep all openings and original timing where possible. Validate damage handling, field metadata, space and A/V offsets during scan, writing and CLI verification in that order.

## Completion Checklist

| Criterion reviewed | Result and evidence |
|---|---|
| Relevant module coverage, function inspection, CLI, configuration, tests and overlap | PASS §§1–2, especially both stream-copy builders and sampling paths |
| Traceable paths and symbols, missing capabilities, current versus proposed behavior and individual reuse decisions | PASS §§1–2 and 5 |
| Integration point, justified changes, API, CLI, settings, errors, naming, compatibility and shared infrastructure | PASS §§2–5 |
| Resolution, exact boundaries, errors and filter resets | PASS §4 rows 1–2 with validation and limits |
| Cadence, isolated timestamps, audio bounds and drift | PASS §4 rows 3–4 |
| Short openings, memory and runtime | PASS §4 rows 5–6 |
| Ordered deliverables, dependencies, checks and fixtures | PASS §6 |
| Architecture decisions and classification of remaining issues | PASS §§3–4 and Decision Summary |
| Markdown location, date, commit, existing paths checked against tree, proposed paths identified | PASS heading and §§1–2, 5–6 |
| Consistency with package layout and final decision | PASS §§1, 5 and Decision Summary |
