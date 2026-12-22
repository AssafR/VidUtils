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
[`locate_breaks.py`](../src/vidutils/breaks/locate_breaks.py), including `prepare_reference` and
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
uv run probe-video landmark $video --window 00:00 05:00 --reference data/buffy_s2_opening_01.png
uv run probe-video transitions $video --window 03:51.224 03:55.224 --patch 0.125,0.125,0.875,0.66
uv run probe-video glyphs $video --window 03:53.384 03:57.4 --patch 0.27,0.73,0.75,0.91
uv run --extra ocr probe-video ocr $video --window 03:53.984 03:56.584 --patch 0.27,0.73,0.75,0.91 --language he --extractor ../video-subtitle-extractor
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

### Version 1: local LLM and two MCP tools

`episode_agent.py` launches `vidutils.cli.episode_mcp` as a local MCP subprocess.
The [server factory](../src/vidutils/mcp/server.py) registers the [episode tools](../src/vidutils/mcp/tools/episode.py). The
agent discovers `get_episode_list` and `scan_text`, sends their schemas to
Ollama, and forwards each tool result back to the model. The model decides
which time range, region and language to try next, then reports its conclusion.
The video and JSON episode guide are supplied when starting the investigation.

Try the complete conversation with simulated OCR first (no video or OCR models
needed). The simulated title appears between 90 and 93 seconds.

```powershell
uv run --extra agent episode-agent --demo --model qwen3:8b
```

For local models that support reasoning, add `--think` to the agent command to
enable reasoning with a larger response budget. Its recorded reasoning is included
in the investigation story. The complete MCP response, including saved image paths,
is retained in the communication log.

### Investigation description template

Use separate sections for each signal and its expected location. Add or omit
sections according to what is known about the recording. A reusable description
can look like this:

```text
Goal
Identify the episode of Buffy the Vampire Slayer using the Season 4 guide.

Evidence 1 — Episode title
- Look near the beginning, in the vicinity of a fade-out and fade-in. The title
  may appear just before, during, or shortly after either transition.
- Search the first eight minutes for a landmark.
- Read Hebrew text in the bottom third of the screen. It may span two lines,
  with an episode number and a title in quotes, superimposed on the image.

Evidence 2 — Closing production slate
- Search the final 20 seconds of the entire video using English OCR.
- Look for a standalone production code near copyright or production text.
- Previous code formats (5V05, 4ADH14) are examples; discover the actual format.
- The final two digits may suggest the approximate episode number.

Cross-reference
- Compare the observed code with nearby entries in the season guide.
- Translate the observed Hebrew title into English and compare meanings.
- Generate several Hebrew translations of candidate English guide titles.
- Compare these suggestions against actual OCR text using MCP fuzzy matching.

Conclusion
- Give the episode ID and title, observed text and code with timestamps,
  and report any missing or conflicting evidence.
```

The agent's system prompt provides the tool-specific investigation instructions
for these steps. Keep the case-specific description focused on the observable
signals, locations and conventions.

When a title is expected within a window around an observed landmark, the model
can call `scan_around(center, before_seconds, after_seconds, region, language, ...)`.
MCP calculates the absolute time bounds, then uses the same OCR implementation
and investigation budgets as `scan_text`. For example, a ±20-second search uses
the landmark timestamp as `center` and passes `20` for both offsets.

When the operator supplies a production-code format ending in two digits, the
model can call `production_code_candidates` with `allow_ocr_substitutions=true`.
The tool interprets `I` and `O` as `1` and `0` in those two positions, preserving
the original OCR text alongside the interpreted code and approximate candidates.

### Text-pattern search

`find_text_pattern` searches for any caller-supplied regular expression in a
normalized video region. Supply either absolute `start` and `end` seconds or
`tail_seconds` relative to the end of the video. For example, the operator can
describe the Angel production-code format and copyright text to the LLM, which
can make this MCP tool call:

```json
{
  "pattern": "\\b[45]ADH[0-9IO]{2}\\b",
  "tail_seconds": 30,
  "region": [0.35, 0.33, 0.70, 0.52],
  "language": "en",
  "interval": 0.25,
  "supporting_text": ["Copyright", "All Rights Reserved", "Film Corporation"],
  "minimum_support": 2,
  "minimum_confirmations": 1
}
```

The supporting phrases are optional literal strings, compared case-insensitively.
Only after the primary regex matches does MCP OCR the supporting region (the
whole frame by default) on that same source frame. Confirmation can require a
specified number of distinct frames with the same matching text. The scanner
stops when the requested confirmation is reached, or at its window or shared
OCR/frame budget. Actual recognizer text, timestamps, supporting observations,
confidence, evidence files and unconfirmed hits are retained in the trace.
The tool requires neither a reference image nor an episode-specific text format.

`scan_production_slate` searches the final seconds of the actual recording using
English multiline OCR, regardless of the title language. It returns raw text
and timestamps without requiring a particular production-code format. Its
configurable broad regular expression looks for standalone alphanumeric lines
with digit-like suffixes. It ranks matches using actual digits, supporting
copyright/production phrases, distinct frames and OCR confidence. The model can use
these observations to infer a new format; if the first dark-frame pass misses,
it can request an unrestricted pass.

### Fade-based investigation

`find_transitions(start, end, kind="fade_out", near_black=true)` exposes the
existing luminance-ramp detector. It returns actual candidate start/end times,
brightness values, nearby dark intervals and following fade-ins. Longer sustained
ramps appear first. Ordinary changes in scene brightness can still create false
candidates. `scan_around` can examine text relative to any returned timestamp.
Each event includes a `title_search_window` covering five seconds before the
transition, the connected dark interval and fade-in, and five seconds afterward.
When a near-black search yields no candidate, the default adaptive retry uses
0.04-second sampling, a minimum ramp duration of 0.12 seconds and a darkness
threshold of 25. Both passes are recorded. Set `adaptive=false` for strict
thresholds, or specify relaxed thresholds explicitly if the first candidate
searches fail to find a title.
The agent also obtains actual video duration from MCP before interpreting tail
search windows. For an explicit season and a code whose prefix is unrelated to
season, `production_code_candidates` accepts `season_override`.

`scan_persistent_text` tracks glyphs across nearby frames, composites the
tracked pixels and recognizes the focused text line in both polarities. It
records the sampled frame times and optionally saves the OCR input images.
For production codes, the OCR search accepts common character confusions.
In the two episode-number positions, `I`, `O`, `S` and `Z` can be interpreted
as `1`, `0`, `5` and `2` respectively. The raw observation is retained alongside
the normalized code so the interpretation can be reviewed.

`episode_planned_agent.py` is an optional evidence-checked workflow for human
descriptions containing a fade, a title location and a closing production-code
clue. Qwen extracts each clue in a separate structured request. The application
executes the resulting MCP searches, then uses the same candidate-by-candidate
reviewer with the actual OCR observations. The example code in the prompt only
defines a pattern. Its final digits remain variable until OCR reads them.

```powershell
uv run --extra agent --extra ocr episode-planned-agent --video $video --guide https://epguides.com/BuffytheVampireSlayer/ --season 2 --extractor ../video-subtitle-extractor --instructions $description --output investigations/buffy-fade
```

The acquisition and model-review logs and stories are saved under the output
directory. The production-code tool rejects a code that has not been observed by
OCR in the current live-video session. OCR substitutions in numeric suffixes are
interpreted only under the supplied production-code convention; raw text remains
available in the trace.

When previous code examples are flexible references or the actual format is
unknown, add `--discover-production`. This mode uses the full episode guide and
treats the supplied season as a hint. Qwen selects a code from actual ranked
slate OCR candidates. It then directs an interactive search agent to find and
scan fade landmarks. The application includes same-frame text lines in the review,
and checks independent candidate decisions before accepting an episode and
title-run pair. The final selection is restricted to the actual guide, the
observed code and the reviewed OCR runs. An unresolved decision is recorded if
evidence validation fails.
The code selector uses a concise direct structured request, with a reasoning
retry if the response is incomplete or invalid. A separate request interprets
the selected code's numbering convention. Neither step identifies the episode.
Each candidate fade window is also reviewed separately to select plausible OCR
title runs. A separate translation request translates each selected title into
English without the episode guide or production code. The candidate reviewer
then compares these translations, independently generated localized guide
titles, and MCP's fuzzy matches. All stages have bounded structured outputs.

### Interactive search agent (teaching example)

`episode_search_agent.py` implements the title-search loop. Code interpretation
and final episode comparison remain separate, small model tasks.

1. **Observe.** The application provides the description, allowed time range,
   previously searched windows, actual fade landmarks, compact OCR runs and
   remaining OCR budget.
2. **Decide.** Qwen selects one available action and gives a reason. It can choose
   `find_fades`, `scan_title`, `review`, or `unresolved`. A second, small request
   obtains the action-specific arguments with all required schema fields. This
   avoids optional fields silently disappearing from small-model responses.
3. **Validate.** The application checks time bounds, references to actual MCP
   landmark IDs, supported OCR modes and duplicate searches before execution.
   It parses timestamp strings deterministically rather than relying on the
   model to convert minutes to seconds. After detecting new landmarks, it
   requires at least one title scan before another fade search can be selected.
4. **Act.** MCP performs fade detection or OCR. Full observations remain in the
   communication log. Compact summaries become part of the next model request.
5. **Repeat.** Qwen can choose a new time window or adjust its search based on
   the returned evidence. A final review is required before an episode can be
   accepted. An action budget prevents unbounded loops.

For example, Qwen may prioritize 03:00–06:00, observe that no qualifying fade
was found, and choose 00:00–03:10 next. If a landmark is detected, it can scan
the recommended title window, refine the crop or switch OCR mode. The earlier
window order is a hint to the model, and later actions depend on actual results.
The application stops when Qwen requests a review of collected OCR or declares
the search unresolved. Invalid actions are logged and returned as feedback.
If repeated invalid or duplicate actions prevent progress, the application
passes any already collected OCR to the independent evidence reviewer. An
explicit unresolved decision or lack of OCR still stops the investigation.

The deterministic tests in `tests/test_episode_search_agent.py` exercise the
same loop with a simulated model and MCP, including a miss followed by a new
window, actual landmark selection, and rejection of an out-of-bounds action.
For a guided progression of eight increasingly complex simulation exercises,
including an optional live local-model demonstration, see the
[MCP and agent design lesson](mcp-agent-lesson.md).

For production-code investigations with both landmarks and title OCR already
recorded, `episode_candidate_review.py` provides a separate decision review using
the same model. It groups adjacent similar OCR reads, requests an independent
comparison of each nearby guide title with the observed text, and then asks the
model to choose actual evidence IDs. The reviewer resolves these IDs to the
original OCR text and guide entry instead of relying on model-generated copies.
It does not decode the video again or read previous model conclusions. The user
supplies the case-specific title hints and the focus window.

For each nearby guide title, Qwen first proposes plausible localized
translations in two independent requests, one direct and one with reasoning
enabled. Neither request sees the OCR. `compare_text_suggestions` takes those
strings and actual OCR variants grouped by observation ID. MCP returns the
best suggestion per observation and the best observation for each suggestion,
with normalized character similarity, Levenshtein edit distance and explicit
differences. Edit similarity is one minus edit distance divided by the longer
normalized title length. MCP can rank by either similarity metric using
`rank_by="similarity"` or `rank_by="edit_similarity"`. English OCR
uses the original guide title directly. The candidate
review and final decision use both the scores and semantic evidence. Short
titles can have low scores after a single character error, and the quality of
the generated translations affects the usefulness of this evidence. The trace
records the suggestions, comparisons and original OCR separately.

```powershell
uv run --extra agent --extra ocr episode-candidate-review --trace investigations/example/trace.jsonl --output investigations/example/review --language he --focus-seconds 8 --instructions "The Hebrew title is near the opening copyright landmark, between actor credits and spoken dialogue. Compare its actual meaning with the approximate production-code neighborhood."
```

The review accepts the production-code convention of season digits, letters and
two final episode digits, with optional OCR I/1 and O/0 errors. It keeps its own
communication log and story. The eight-second focus in the example is a
case-specific first pass after the full ±20-second OCR scan. Wider review windows
can be requested for recordings where the title appears farther from the landmark.
If the closing-reference comparison misses but a direct OCR scan of its recorded
tail search window reads a production code, `--allow-tail-ocr` permits the review
to consider that actual code. The closing landmark remains recorded as missing.

For real local video and the existing OCR models, use the Jeremiah sample
described in `data/subtitle_locations.md` (set `$video` to its path):

```powershell
uv run --extra agent --extra ocr episode-agent --video $video --guide data/jeremiah-season-1-titles.json --extractor ../video-subtitle-extractor --instructions "Look for the English title between 210 and 300 seconds, in the middle third of the screen. Verify it on multiple frames and match it against the episode list."
```

Alternatively, pass the epguides.com show URL directly. The MCP server's
`get_episode_list` tool downloads the page on first use and caches it under
`data/epguides-cache/`. `--season` limits the returned list while the cache
contains the whole show. `--refresh-guide` requests an updated copy.

```powershell
uv run --extra agent --extra ocr episode-agent --video $video --guide https://epguides.com/Jeremiah/ --season 1 --extractor ../video-subtitle-extractor --instructions "Search for the English episode title between 210 and 300 seconds, in the middle third of the screen."
```

The importer also works independently of MCP and OCR:

```powershell
uv run epguides Jeremiah --season 1
```

### Repeatable real-video acceptance tests

The first case is The West Wing, season 2. The reference recording has a single white Hebrew title on a black screen in
the lower third, within the 02:00–08:00 search range and the normalized
10%–90% frame bounds. `dark_background_only` filters out most dialogue
subtitles before OCR. `single_line` directly recognizes a tight crop of the
bright Hebrew title. The test checks the model's episode ID and its raw OCR
evidence, then uses a separate narrow MCP scan to independently verify the
observed title on distinct frames. It saves `verification.jsonl` and
`verification.md` alongside the investigation. This checks actual observations,
including when a model incorrectly claims that it has corroborated a title.

```powershell
$env:VIDUTILS_RUN_REAL_EPISODE_TESTS = '1'
uv run --extra agent --extra ocr pytest tests/test_real_episode_investigations.py -q
```

Each JSON file under `tests/episode_cases/` defines a recording, its episode
guide and natural-language search instructions, its expected episode ID/title
and raw OCR text, and independent verification settings. The expected answers
are used by the test only. To add a recording, copy the existing JSON case and
edit these fields. The tests automatically discover new cases. Run one case
with `-k west_wing_s02e03`, or omit `-k` to run all cases.

The second case, `west_wing_s05e12`, has an English title in the middle and a
quoted Hebrew title in the lower third of the same black screen. Its expected
OCR text is keyed by language (`ocr_text_by_language`) and it defines both
regions in `verification.regions`. The test requires evidence from both
languages during the investigation, and independently verifies that both
titles appear on at least two identical source-frame timestamps. Dialogue
subtitles and unrelated English headlines cannot satisfy this condition.

The `jeremiah_s02e08` case supplies a reference frame through `--reference`.
This enables the MCP `find_landmark` tool, which calls
`locate_breaks.find_reference_matches` with its existing center-cropped,
luminance-normalized, shift-tolerant MSE comparison. The LLM searches for a
matching landmark and derives the subsequent title-search window from the
returned timestamp. The test additionally requires the bilingual title
evidence to fall within the case's `landmark.max_offset_seconds` after an
actual landmark match. The expected landmark time is not supplied to the LLM.
For a relative window, `scan_text(start=335, duration_seconds=60, ...)`
computes the absolute end in Python; the model can alternatively supply
`end=395` instead of `duration_seconds`.
The stylized English font produces systematic OCR substitutions on individual
raw frames, so this case permits 0.8 normalized string similarity for raw
English verification, alongside exact Hebrew evidence on the same frames.
The investigation itself must still contain the exact normalized titles and
the actual episode-guide response.
The case uses a four-call budget to make the intended sequence explicit: guide,
landmark, English OCR, and narrow Hebrew OCR. Unrestricted attempts showed that
the small local model could continue scanning dialogue after finding the title
and change its answer incorrectly. This budget is a case setting, not a global
limitation on future investigations.

The `angel_s04e14` case uses a landmark and a Hebrew-only title over ordinary
moving footage. It requires the final answer to cite the actual title OCR
text (`expected.require_title_in_answer`), because an initial investigation
matched the correct guide entry for the wrong reason, citing dialogue instead
of the title. The case uses recognition-only Hebrew OCR and does not require
a black background or bilingual evidence.

The `angel_s04e14_two_signals` case adds a closing-credit reference supplied
with `--closing-reference`. `find_closing_landmark` searches the final 30
seconds by default. Its optional `ignore_y_band` excludes a normalized
horizontal band from the existing locate_breaks MSE comparison, including
a margin for pixel shifts, while preserving the original matched frame for
OCR. `production_code_candidates` interprets a code using the operator's
stated convention (initial digits = season, last two digits = nominal
episode) and returns guide entries within ±2 episodes by default. This is
advisory evidence; the actual Hebrew title remains necessary for a match.

To validate a completed run without calling Ollama or OCR again, set
`VIDUTILS_EPISODE_TRACE` to its `trace.jsonl` path and select the corresponding
case with `-k`. If verification has not been saved, also enable the live test
flag to perform only the independent scan. The live test uses the video path
in the case file by default (override with `VIDUTILS_EPISODE_VIDEO` when selecting
one case). `VIDUTILS_EPISODE_MODEL` and `VIDUTILS_OCR_EXTRACTOR` can override the
local model and OCR location. Without the live flag or a saved trace, these
acceptance tests are skipped in the regular test suite.

The program prints its final answer and creates a timestamped run folder under
the project's `investigations/` directory, containing `trace.jsonl` and `story.md`.
The Markdown story is generated automatically, even if the investigation ends
with an error. Both paths are printed. `--log` can override the log path, in
which case the story is saved next to it with the same filename stem.
The JSON log contains MCP startup, tool discovery, calls and results, full
Ollama requests and responses, and the final answer. Each
scan defaults to one sample every 0.5 seconds (0.25 seconds for close inspection).
It is limited to 240 sampled frames or 120 seconds of video. The investigation
has separate budgets of 960 sampled frames and 240 actual OCR calls, so
classical CV can sample a wide area while OCR is limited to promising frames.
`--max-tool-calls` defaults to 12.

Temporal filtering is enabled by default in the MCP OCR tool. It uses the
existing persistent-glyph composite method on up to three nearby samples
within 0.75 seconds. Sparse samples use ordinary frame OCR, and a composite
that produces no readable text falls back to the current raw frame. Specify
`temporal=false` for independent frame OCR or a comparison. Composite
observations report all contributing timestamps; overlapping composites are
not independent confirmations.

The agent also saves every actual OCR input by default, even when no text is
recognized, under the run's `evidence/` directory. For a single-line title
it saves the tight crop sent to the recognizer and, when applicable, the
full temporal composite. The investigation story links to these PNGs.
Use `--no-save-evidence` to disable saving. Simulated OCR has no actual image
inputs to save.

Read any investigation as a chronological story with:

```powershell
uv run --no-sync episode-investigation-story investigations/2026-12-20_18-25-21/trace.jsonl
```

Add `--output investigation-story.md` to save a Markdown report. The story
shows the user's instructions, each tool call and its response, observations,
the model's conclusion, and totals. It also works on incomplete logs.

Run the automated transport and agent-loop tests without Ollama or OCR:

```powershell
uv run --extra agent pytest tests/test_episode_agent.py -q
```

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
uv run --extra ocr search-episode-title $video data/jeremiah-season-1-titles.json --extractor ../video-subtitle-extractor --window 03:30 05:00 --region en:0,0.30,1,0.70 --region he:0,0.70,1,1 --interval 1 --evidence jeremiah-title-evidence.png
```

The catalog uses objects with `id`, `title`, and optional `aliases`. Each
alias has `text`, `language`, `source`, and optional `inferred`. A Hebrew
observation can corroborate the result when a matching alias is recorded.
The CLI prints JSON with raw OCR, timestamps, boxes, and ranked candidates.

Render a saved JSON result as text with
`uv run episode-search-story result.json`, or pipe the search command's
stdout into `uv run --no-sync episode-search-story`. The report leads with
the outcome, gives the strongest timestamped OCR evidence for the leading
candidates, then shows a limited selection of other observations. Use
`--candidates` and `--other-observations` to adjust the report length.
