# Episode title finder

Identify a TV episode from the title visible in a digitized recording. The operator usually supplies the show and season, and a file usually contains one episode. The first prototype assumes both. Given a local video and a season catalog, return an episode ID or an unresolved result, with the evidence that led to it.

## What varies across recordings

- Title placement is often consistent within a season. It might follow the opening fade-out or appear during closing credits. Cold opens, tape lead-in, and extra footage make absolute timestamps unreliable.
- The visible title may be in English or Hebrew. Burned-in Hebrew dialogue subtitles are competing text, especially when looking for an occasional English title over ordinary footage. A Hebrew title generally does not overlap Hebrew subtitles in these recordings.
- A title can be brief, missing, or unreadable. A plausible catalog match alone is insufficient evidence.

## Shared Python backend

Start by inspecting the existing video projects. Look for frame decoding and seeking, presentation timestamps, cut and fade detection, frame matching from stream synchronization, and OCR and text-box handling from subtitle extraction. List concrete paths and symbols, proposed reuse, and any API changes. Reuse existing implementations where their behavior fits. Extract common code when there are actual callers for it, and keep dependencies such as OCR optional for callers that only need video access.

Keep the core callable from Python. The batch pipeline, MCP tools, and class exercise should share the same decoder, sampling code, OCR interface, and matching logic.

1. **Locate the search window.** Use classical CV to find a recurring opening or closing landmark, then apply a configurable offset and window. A season profile can start with a landmark template, window, crop, and preferred OCR language calibrated from two or three marked episodes. If a landmark is missing or ambiguous, record that and try a bounded fallback window. Treat crop coordinates consistently across video sizes.
2. **Collect text evidence.** Use classical CV for image processing outside OCR, including crop preparation and any deinterlacing or contrast adjustment. Run modern local OCR on sampled frames. Preserve the source timestamp, text, box, and OCR score. Group recurring observations across frames. For English titles, start outside the usual subtitle band if the season profile supports it. For Hebrew titles, prefer the expected position and persistence. Allow a wider retry when the initial crop misses the title.
3. **Match against the season.** Use a catalog keyed by episode ID with English titles and documented Hebrew aliases when available. Track the provenance of aliases and give optional inferred translations less weight. Preserve raw OCR text and normalize a copy for matching, including Hebrew reading order where needed. Consider distinctive words, fuzzy string similarity, agreement across frames, and whether the match clearly beats the next candidate. Allow unresolved when the title is absent, the evidence conflicts, or the match is weak.
4. **Report the result.** Include the episode ID and catalog title if matched, raw OCR text, source timestamp, and a local evidence frame. For unresolved results include the reason and any plausible candidates. Keep scans read-only with respect to the source video.

### Landmark strategies to consider

1. **Fade-out after a representative frame.** Match a reference frame, then look for a fade-out around X seconds after the match. Use the detected fade-out as the landmark.
2. **Fixed offset from a reference frame.** Match a reference frame and use the time Y seconds after the match as the landmark.

Both strategies can reuse the reference-frame matching infrastructure in
[`locate_breaks.py`](../locate_breaks.py), including `prepare_reference` and
`PreparedReference` for scoring sampled frames against a template.
For a closing slate, call `find_reference_matches(..., min_tail_s=None)` to
allow hits in the last 30 seconds of the recording.

## Two MCP interfaces over the same backend

| Interface | Tools | What the agent decides |
|---|---|---|
| Player controls | `open_video(video_id)`, `seek(session_id, seconds)`, `step(session_id, delta_seconds)`, `inspect(session_id, window_seconds)` | Where to move, what to inspect, and whether to backtrack |
| Batch queries | `find_landmark(video_id, template_id, start, end)`, `scan_text(video_id, start, end, region, language)` | Which landmark, time window, crop, and language to try |

The player tools maintain a session playhead. Report actual observation timestamps so a trace can be replayed. Batch queries use explicit ranges and leave the playhead alone. Return structured observations such as fades, cuts, OCR text, boxes, and scores. Keep the runtime agent local and text-only. Evidence frames are for human review.

Run the fixed Python pipeline as the baseline. The agent can investigate ambiguous results by widening a window, changing a crop, or trying a different OCR language. The same tools should also support a player-first investigation from the start.

### Evidence beside the video

When the host accepts an episode match, save an evidence sidecar beside the
source recording. For example, `Buffy 3_07.mkv` can have
`Buffy 3_07.episode-evidence/` containing `result.json` and the strongest
evidence PNG, such as a title composite or a frame showing the closing slate.
Record the selected episode ID and title, source-relative times or spans,
the crop and OCR mode, raw OCR and confidence, and relative paths to the
saved images. Include both clues when they independently support the result.

An MCP server can expose a narrow `save_episode_evidence(video_id, result_id)`
operation. The host should call it after accepting a result. The server
resolves registered IDs and chooses the sidecar location. Repeated saves
should avoid overwriting existing evidence, and a write failure should be
reported separately from the identification result. The recording itself
remains read-only.

The model receives structured observations and evidence IDs. PNGs stay on
disk for human review and can be supplied separately when a visual
investigation calls for them.

### Local probe prototypes

`video_probes.py` exposes reference matching, fade and dark-interval detection,
and temporal bright-stroke tracking. `probe_video.py` exposes those functions
and the existing OCR scan as separate JSON commands. Each accepts a bounded
time window and a normalized `x0,y0,x1,y1` patch. A landmark patch applies to
both the reference and the video. Smaller patches can exclude subtitle
bands from fade measurements or exclude the variable code on a closing slate.

For the Buffy recording, set `$video` to the path in `data/subtitle_locations.md`.
These examples show the sequence used in the first probe. Later windows were
chosen from the observations of the previous steps.

```powershell
uv run probe_video.py landmark $video --window 00:00 05:00 --reference data/buffy_s2_opening_01.png
uv run probe_video.py transitions $video --window 03:51.224 03:55.224 --patch 0.125,0.125,0.875,0.66
uv run probe_video.py glyphs $video --window 03:53.384 03:57.4 --patch 0.27,0.73,0.75,0.91
uv run --extra ocr probe_video.py ocr $video --window 03:53.984 03:56.584 --patch 0.27,0.73,0.75,0.91 --language he --extractor ../video-subtitle-extractor
```

The glyph probe reports the first and last sampled observations, a source
pixel bounding box, representative times, persistent-pixel count, and mean
frame-to-frame change outside the tracked strokes. The temporal filter can
also pick up credits, stable graphics, and scene edges. Use the transition,
placement, and OCR evidence together when interpreting a track.

For an OCR diagnosis on a glyph composite, use the `composite` probe with
`--language he --extractor ../video-subtitle-extractor --compare-ocr`.
Choose a patch that contains the entire title line with a little padding.
The report compares the same crop with and without small disconnected
components, then sends both versions directly to the Hebrew recognizer.
Use `--max-speck-area` to set the component size in pixels. The direct trial
interprets the entire patch as a single line and returns the raw recognizer
output. Compare the readings against the visible title before treating a
confidence change as an improvement.

## First prototype and class comparison

Choose one season with known labels. Calibrate on a few episodes and evaluate on separate episodes. First run the Python baseline on the held-out clips. Then expose the same backend through MCP and compare player-only with player-plus-batch access. Include an expected title, a title outside the expected window, and a clip with no readable title or a misleading subtitle. Use English and Hebrew examples where the test material permits.

Keep the model, catalog, clips, OCR engine, and maximum number of OCR frame evaluations the same across agent runs. Log decoded frames or video time scanned, tool calls, wall-clock time, correct IDs, wrong IDs, and abstentions. Review the traces to see which observations led to useful retries and whether a fixed rule could have made the same decision.

## First Codex pass

Inspect the local workspace and propose the smallest one-season prototype based on the code that exists. Identify reusable components by file path and symbol, any gaps in the workspace, and which parts of the proposed API should adapt to existing contracts. Review the design before implementing it.

## Run the bounded search

The Python entry point is `episode_title_finder.find_episode_title`. It accepts
a time window in stream-relative seconds, normalized regions labeled by
language, a catalog, and OCR callables. `scan_text` and `rank_episodes` can
also be called independently.

For the Jeremiah sample, the PowerShell command below uses the known search
window and both location bands. Set `$video` to the path in
`data/subtitle_locations.md`. The frame budget counts sampled frames. OCR
calls are counted separately because one frame can invoke both engines.

```powershell
uv run --extra ocr search_episode_title.py $video data/jeremiah-season-1-titles.json --extractor ../video-subtitle-extractor --window 03:30 05:00 --region en:0,0.30,1,0.70 --region he:0,0.70,1,1 --interval 1 --evidence jeremiah-title-evidence.png
```

The catalog uses objects with `id`, `title`, and optional `aliases`. Each
alias has `text`, `language`, `source`, and optional `inferred`. A Hebrew
observation can corroborate the result when a matching alias is recorded.
The CLI prints JSON with raw OCR, timestamps, boxes, and ranked candidates.

Render a saved JSON result as text with
`uv run episode_search_story.py result.json`, or pipe the search command's
stdout into `uv run --no-sync episode_search_story.py`. The report leads with
the outcome, gives the strongest timestamped OCR evidence for the leading
candidates, then shows a limited selection of other observations. Use
`--candidates` and `--other-observations` to adjust the report length.
