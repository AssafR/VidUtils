# Episode Name Locator

## Project retrospective, architecture, experiments and lessons

**Snapshot: 21 December 2026.** This document is a standalone source for a detailed technical presentation in NotebookLM. It synthesizes the VidUtils repository, its design notes, Git history, automated test cases and saved local investigations. The repository calls the project Episode Title Finder or Episode Finder as well as Episode Name Locator. The latest working tree includes development beyond the most recent commit, including the interactive search controller. Historical experiment results describe particular runs and versions. They should not be interpreted as a measured accuracy rate for the latest version.

## 1. The problem and the original idea

Digitized VHS recordings of television shows often have cassette labels, file numbers, incomplete metadata and sometimes incorrect season information. Identifying an episode manually requires scrubbing through a long recording, recognizing an episode title or production identifier, and looking up the episode in a guide. A forty-minute recording may contain only a few seconds of useful title information.

The project automates that investigation. Its main input is a local video, with an episode catalog or show name and potentially a season hint, reference image and description of the expected clues. Its output is an episode identity such as **S02E05 — Reptile Boy**, with supporting text, times, images and an explanation. Inconclusive and conflicting investigations can return unresolved. The recording is read-only during the investigation.

The original scope assumed one episode per file and a season usually known in advance. The eventual experiments showed that even season hints can be unreliable. The project therefore moved toward discovering the actual title and production code before deciding which episode is present.

The conceptual breakthrough is to exploit the conventions of television production. A recurring title placement, opening credits, a fade to black, a distinctive landmark and a closing production slate can reduce forty minutes of video to a few seconds of evidence. The title may be in English, Hebrew or both. A text-only local language model can direct the investigation using descriptions of what it expects and observations returned by specialized video tools.

### Why the problem is technically interesting

- A title may be brief, over moving footage, displayed on black, or absent altogether.
- The title's position in absolute time varies because of cold opens, introductions, tape lead-in and edits. Relative position after an audiovisual landmark is more dependable within a series.
- Burned-in Hebrew dialogue subtitles, cast credits, series logos, timestamps and background graphics compete with the episode name.
- Analog video quality, stylized fonts, interlacing, low resolution, compression and background texture introduce systematic OCR errors.
- A Hebrew broadcast title can be a free localization or a pun. An exact English translation is often unavailable.
- Production numbering can differ from broadcast order. The last digits of a code may give an approximate episode number, with the prefix governed by a show-specific convention.
- A correct-looking answer can be produced from incorrect evidence. Reproducible evidence is an essential part of success.

## 2. System objectives and principles

The application has three related purposes.

1. **Practical archive utility.** Find an episode's canonical name and ID from the surviving recording.
2. **Computer vision and OCR experiment.** Use signal processing to make short, degraded text easier to locate and recognize.
3. **Agentic AI teaching example.** Compare a fixed Python pipeline, an LLM with MCP tools, and an observe–decide–act search loop. The same video-processing backend makes the approaches directly comparable in principle.

Important engineering principles that emerged during implementation include bounded search ranges, actual presentation timestamps, language-specific OCR, optional OCR dependencies, evidence preservation, deterministic checks around model decisions, and an explicit unresolved outcome. Classical algorithms do measurable image work. The model handles semantic translation, clue interpretation and adaptive search choices. Validation and evidence linking are application responsibilities.

## 3. Evolution of the project

| Date | Milestone | What changed |
|---|---|---|
| 9 Dec 2026 | Initial design (`3e44ed6`) | One-season prototype, reusable backend, reference landmarks, title OCR, catalog matching, evidence and proposed MCP interfaces. |
| 9 Dec | First working pipeline (`15f39b1`) | Bounded scan on a Jeremiah recording with a known time window and bilingual regions. |
| 16 Dec | Diagnostic tooling (`ea94485`) | Hebrew detection and direct recognition, video probes, transition detection, temporal glyph analysis, OCR comparisons and a readable search report. |
| 16 Dec | Landmark infrastructure (`7581738`) | Existing reference matching can disable the minimum tail limit, enabling closing-slate matches. |
| 20–21 Dec | MCP and local LLM experiments (`19553f5`) | Ollama integration, episode guide retrieval, landmark and text searches, code neighborhoods, independent candidate review, full communication logs and real-recording cases. |
| 21 Dec | Fade and translation workflow (`83da836`) | Adaptive fade searches, persistent text composites, structured plan extraction, actual-code validation, fuzzy translation comparison, Buffy regression. |
| 21 Dec, current development | Discovery and interactive agent | Flexible production-code discovery, full-show guide when season is uncertain, small structured model tasks, actual landmark IDs, iterative search state and independent review. |

The evolution is significant. The first implementation answered a narrowly specified recognition problem. The MCP implementation let a model choose observations. The subsequent versions made acquisition, interpretation, translation and acceptance distinct stages while giving the search controller controlled autonomy.

## 4. Architecture overview

The project is part of the Python VidUtils workspace. It reuses the wider video-processing library and a neighboring subtitle extraction project. Python 3.13, uv, PyAV, NumPy, OpenCV and local OCR are central dependencies. The optional `agent` extra includes the MCP Python library. The optional `ocr` extra includes PaddleOCR, PaddleOCR-Hebrew, PaddlePaddle GPU and a compatible ONNX Runtime/GPU stack. The subtitle extractor supplies OCR engines and model integration. Ollama serves local language models, commonly Qwen3 8B in the investigations. Some saved experiments also use Qwen3 14B.

### Logical architecture

```text
Operator description / recording / guide / optional references
                             |
                   Python application host
                             |
                  Local Ollama language model
                   plans / actions / reviews
                             |
                   MCP client over stdio
                             |
               Episode Finder MCP tool server
                 |             |             |
             Video CV         OCR       Catalog & matching
                 |             |             |
         PyAV + OpenCV    OCR engines    JSON / epguides cache
                 |             |             |
           actual times + text + boxes + codes + scores
                             |
        validated evidence, independent comparisons, decision
                             |
           trace.jsonl + story.md + evidence PNG files
```

The host asks the model for a next action or a structured decision and sends validated tool arguments to the MCP subprocess. MCP reads the actual video, executes the algorithms, and returns structured observations. The model receives text, metadata and evidence references. Saved PNGs let a human inspect the exact visual evidence.

### Component map

| Component | Responsibility |
|---|---|
| `video_sampling.py` | Timestamp-based seeking and sampling, stream-clock handling and decoded frame observations. |
| `locate_breaks.py` | Reusable prepared reference frames, shift-tolerant comparison and reference matches. |
| `video_probes.py`, `probe_video.py` | Bounded reference, transition, glyph tracking and composite probes. CLI emits structured JSON. |
| `temporal_glyphs.py` | Classical image morphology and stable bright-stroke composites. |
| `ocr_diagnostics.py` | Tight or focused single-line crops, speck removal and controlled OCR comparisons. |
| `search_episode_title.py` | Baseline CLI, local English and Hebrew OCR adapters and catalog loading. |
| `episode_title_finder.py` | Typed OCR observations, regions, aliases, candidate ranking, normalization, edit-distance comparison and baseline search. |
| `epguides.py` | Parse, load and cache the show's episode guide, with optional season filtering. |
| `mcp/server.py`, `mcp/tools/episode.py` | Tool exposure, actual video session state, search budgets, evidence files, structured observations and code interpretation. |
| `episode_agent.py` | General local LLM tool loop, MCP startup and complete trace recording. |
| `episode_planned_agent.py` | Structured clue extraction, explicit acquisition workflow, and flexible production-code discovery. |
| `episode_search_agent.py` | Interactive controller for finding fades and scanning likely title windows using the accumulated observations. |
| `episode_candidate_review.py` | Replay OCR, group title runs, generate translations, score string comparisons and validate evidence selections. |
| `episode_search_story.py`, `episode_investigation_story.py` | Human-readable Markdown from baseline JSON or MCP communication traces. |

The original design also proposed player-style MCP controls (`open_video`, `seek`, `step`, `inspect`) for a classroom comparison of incremental navigation with efficient batch query access. The implemented episode tools are primarily bounded batch queries. A session playhead and a generalized season-profile system remain design ideas in the original document.

## 5. Video processing and locating useful evidence

### Timestamp sampling

Video frame numbers and packet ordering can be troublesome with real video, especially compressed formats. The project therefore uses stream-relative presentation times and reports actual observed timestamps. `video_sampling.sample_video` yields sampled frames. The backend can seek to a requested time and decode forward from an appropriate earlier point. OCR evidence carries its time and source-frame coordinates, allowing the observation to be replayed.

Regions use normalized coordinates `x0,y0,x1,y1` from 0 to 1. For example, `[0,0.67,1,1]` is approximately the bottom third of a picture. This makes a region definition portable across resolutions and processed versions of the same recording. The initial Jeremiah scan used distinct English and Hebrew bands. The interactive search controller presents a small vocabulary of full frame, upper third, middle third, bottom third and main picture.

### Reference-based landmark detection

The earliest design relied on recurring visual landmarks. A reference image from the opening sequence can be searched for across the first few minutes. The matched frame supplies a relative search point. The underlying reference matching was reused from video break detection rather than built again. The comparison uses luminance normalization, a center crop, a tolerance for small image shifts and mean squared error (MSE).

For a closing slate, a stable template can locate the credit screen while an excluded horizontal band masks the changing production identifier. The masking includes a margin for allowed pixel shifts. The actual match image is still available for OCR. The implementation allows matching near the physical end of the recording by disabling the usual minimum trailing-segment restriction.

Reference matching can fail when visual variants of the opening or closing slate differ too much. The experiments consequently introduced a reference-free alternative based on fade detection and direct slate OCR.

### Fade-out, dark interval and fade-in

Fade detection samples the mean luminance over a selected patch. A decreasing ramp toward darkness is a fade-out candidate. An increasing ramp is a fade-in candidate. The detector also reports dark intervals. Main-picture cropping can avoid white subtitles, tape edges and overlays that otherwise distort darkness measurement.

In `video_probes.py`, the transition detector uses defaults including minimum luminance change of 12, minimum ramp duration of 0.2 seconds and dark luminance threshold of 10. The MCP `find_transitions` tool returns candidate time ranges, brightness values, adjacent darkness and fade-ins. Longer sustained ramps are ranked first. An ordinary dark scene can still generate a plausible ramp, so a fade provides a search landmark and the title OCR provides identification evidence.

When the initial near-black search has no results, adaptive retry can sample at 0.04-second intervals, accept ramps of 0.12 seconds and relax the darkness threshold to 25. The trace records both attempts. This was introduced because a tape can have a fast fade or a dark floor above nominal black.

An event's recommended `title_search_window` includes five seconds before the fade, the connected dark period and fade-in, and five seconds after. Titles may appear before, during, or after the transition. The early fixed workflow used a short period after a fade; the broader relative-window logic emerged from difficult recordings.

### Temporal glyph processing

Overlay title letters tend to remain relatively stable over several frames while the footage behind them moves. This is an opportunity for classical CV before OCR.

`temporal_glyphs.glyph_response` uses a 9×9 rectangular morphological top-hat filter to isolate locally bright structures. The implementation gates the response on grayscale luminance (at least 135) and, in the composite, retains responses of at least 35 that persist through a fraction of the sampled frames, normally 70%. It restores the bright interior of thick letters near retained stroke edges using dilation and a brightness test. A median-based intensity transformation renders the persistent strokes as dark text against a white background.

`video_probes.track_glyphs` and composite functions expose text-like stable regions, bounding boxes, representative times, pixel persistence and changes outside the strokes. Stable scene edges and credits can also survive the filter. Their interpretation requires placement and text evidence.

MCP's ordinary text scan can use up to three nearby frames within 0.75 seconds to construct a composite. Sparse samples fall back to raw-frame OCR. If a composite has no readable text, the current raw frame can also be tried. `scan_persistent_text` offers targeted compositing of a suspected title span, with focused recognition in both polarities.

Overlapping composites can share frames. Their OCR results can improve transcription quality, but counting them as independent confirmations would overstate the evidence. Source times are preserved for this reason.

### OCR modes and diagnostics

The system supports ordinary multilingual detection plus recognition, direct single-line recognition, focused single-line cropping, temporal multiline OCR and raw OCR. Single-line recognition is useful for a short subtitle when the text detector fragments or rejects it. A two-line title can require the multiline path. English and Hebrew engines interpret separate regions with shared sampling.

`ocr_diagnostics.py` can compare detected text with direct recognition of tight crops, test different polarities and remove small disconnected components. Removing specks may help with VHS noise but can erase meaningful glyph details. The debug tool preserves raw recognizer outputs, and a human can compare the processed crop with the actual title. OCR confidence is a model score about the reading and should be evaluated alongside visual and semantic evidence.

Dark-background filtering is especially effective for shows such as The West Wing where the title is white on a black card. It would miss Angel or Buffy titles over normal footage. Operator descriptions and the adaptive controller determine which mode is appropriate.

## 6. Episode guide and deterministic matching

The guide provides canonical episode IDs and English titles. A local catalog JSON can additionally contain localized aliases with `text`, `language`, `source` and an `inferred` marker. Provenance matters because a generated translation may differ from the title actually used by a broadcaster.

The epguides importer accepts a show name or show URL, parses the episode listings and caches the full guide locally under `data/epguides-cache/`. Season filtering is applied to the returned entries. `--refresh-guide` requests a new download. Discovery mode retains the full catalog so an incorrect season assumption can be corrected.

### First deterministic pipeline

The fixed Python entry point `find_episode_title(video, window, regions, catalog, engines, ...)` scans the requested regions and ranks possible episodes. The matcher normalizes title text for comparison and considers one to three consecutive OCR lines, enabling multi-line titles. Original text is retained. It compares observations with aliases in the same language using `SequenceMatcher` similarity.

Current baseline defaults include minimum similarity 0.82 and minimum OCR confidence 0.45. The score multiplies similarity by `0.85 + 0.15 × confidence`, penalizes inferred aliases with a factor of 0.85, and adds 0.03 per additional matched language. The strongest observation determines much of the ranking. These values are heuristic ranking scores.

Acceptance requires an adequate candidate, a documented match, a lead of at least 0.06 over the next candidate when present, and corroboration from at least two source times or two languages. The result has reasons such as `no_readable_text`, `no_catalog_evidence`, `unverified_alias`, `ambiguous_catalog_match` and `insufficient_corroboration`.

This pipeline is fast to understand, reproducible and useful as an experimental baseline. Its main dependency is knowing approximately where to search and having language-appropriate aliases.

## 7. MCP and the local LLM

MCP (Model Context Protocol) gives a language model structured access to domain-specific capabilities. The Python host in `episode_agent.py` launches `vidutils.cli.episode_mcp` as a local subprocess over standard input/output, initializes an MCP session, discovers tools and supplies their schemas to Ollama. The model requests a tool call. The application calls the server, records the response and forwards the result. The model can then choose a different tool, a narrower search or a conclusion.

The first teaching demo exposed `get_episode_list` and `scan_text`. It used simulated OCR that returned the title `SECOND WIND` between 90 and 93 seconds. This allowed debugging the conversation and tool transport without a recording or OCR models. The agent then expanded to real recordings and additional tools.

| Tool | Purpose |
|---|---|
| `get_video_info` | Actual duration, needed for searches relative to the end of a file. |
| `get_episode_list` | Retrieve canonical titles and IDs. |
| `find_landmark` | Match a supplied opening image within a bounded range. |
| `find_closing_landmark` | Find a closing reference in the tail, with optional changing-band mask. |
| `find_transitions` | Find light-to-dark or other transition candidates and recommended title windows. |
| `scan_text` | OCR a language, region and time window, applying selected preprocessing. |
| `scan_around` | Convert relative before/after offsets around an observed timestamp to absolute bounds. |
| `scan_persistent_text` | Composite stable glyphs and recognize a focused title. |
| `find_text_pattern` | Look for a supplied regular expression, optional supporting literal phrases and required confirmations. |
| `scan_production_slate` | Discover actual standalone alphanumeric candidates from the recording tail. |
| `production_code_candidates` | Interpret the observed code and return nearby guide entries under a numbering convention. |
| `compare_text_suggestions` | Deterministically compare proposed translations with observed OCR variants. |

The standard scan samples every 0.5 seconds, with 0.25 seconds useful for close inspection. A single scan is limited to 240 sampled frames or 120 seconds. Investigation state has separate limits of 960 sampled frames and 240 OCR calls. The general agent defaults to 12 tool calls. Separating sampled frames from OCR calls matters because one source frame can be processed in multiple languages, modes or regions. Classical CV can search larger windows cheaply while OCR remains focused.

The general tool loop was valuable for investigating model behavior. It also exposed several limitations of small local models. They sometimes omitted arguments, continued searching after finding evidence, confused times, made unsupported interpretations or ended with a plausible answer that cited the wrong observed text. Those failures motivated smaller model tasks and stronger validation.

## 8. Production codes as independent evidence

Many shows have a production slate within their final seconds. The slate often contains a short alphanumeric identifier near copyright or production-company text. The code can be useful even when the localized title is difficult to recognize.

Two strategies evolved.

1. **Known format.** Search a specific region for a regex such as `\b[45]ADH[0-9IO]{2}\b`, with optional supporting phrases such as Copyright, All Rights Reserved and Film Corporation. Supporting text is checked on the same frame only after a primary regex hit. The caller can require several supporting phrases and multiple distinct matching frames. The search can stop once confirmed.
2. **Unknown or variable format.** OCR the actual recording tail, initially with a dark-background filter, then use unrestricted OCR if necessary. Rank standalone alphanumeric lines by digit evidence, production or copyright context, distinct frames and OCR confidence. Give the model actual candidates to select from. A separate task interprets the selected numbering scheme.

For example, the Angel code `4ADH14` can suggest season 4 and an episode near 14. Buffy `5V05` belongs to a convention in which the first character does not express the season in broadcast numbering. An explicit season override accommodates that case. Given a nominal episode number, the default candidate neighborhood is ±2 episodes in the relevant season, because production sequence and airing sequence may differ.

OCR frequently mistakes similar characters. In the two final digit positions, `I`, `O`, `S` and `Z` can be interpreted as 1, 0, 5 and 2 under the stated convention. The raw observation is retained, so `SVOS` can be reported with normalized `SV05`. Substitution is constrained to the relevant positions. The server validates that a submitted code was observed during the current live-video session, which helps prevent a model from reusing the example digits as if they came from the recording.

Production code plus independently localized title is more informative than either clue alone. Ambiguous titles such as a two-part episode may share the same localization, in which case the production code can help distinguish the installments.

## 9. The structured investigation and search controller

The planned agent extracts fade, title and production-code clues in separate structured model requests. The application validates each plan and retries invalid outputs. The strict workflow searches a supplied code format, searches for fades and scans their nearby title windows. It retains the acquisition trace and sends the observations to a separate candidate reviewer.

The `--discover-production` workflow was introduced for uncertain formats and season hints. It obtains the actual video duration and full guide, discovers slate codes, selects an actual code, interprets its convention, and then runs the interactive title-search agent. If a selection response is incomplete, a reasoning-enabled retry may help. Each task has narrowly bounded output.

The current interactive controller in `episode_search_agent.py` makes the search itself agentic.

```text
OBSERVE: description, allowed time range, past searches, actual landmark IDs,
         OCR runs, recent errors and remaining OCR budget
    |
DECIDE: select find_fades / scan_title / review / unresolved
    |
GET ARGUMENTS: separate structured request for the chosen action
    |
VALIDATE: permitted bounds, actual IDs, supported modes, duplicate checks
    |
ACT: invoke MCP and record full response
    |
UPDATE: compact observed text runs and discovered landmark state
    |
REPEAT or REVIEW
```

Small schemas require all fields. Time arguments can be strings in seconds or minutes and seconds, parsed by Python instead of relying on the model's arithmetic. A fade result receives an ID such as `F01`, which later actions must reference. An action cannot select an invented landmark, exceed its allowed search window or blindly repeat an identical query. When a new landmark is pending, the controller requires a title scan before allowing another fade search.

Available OCR modes include `multiline_temporal`, `multiline_raw`, `single_line_focused` and `persistent_single`. The agent can narrow the window, change its region or mode based on the previous scan. It sees compact OCR run summaries rather than every verbose tool observation, while the complete evidence remains in the trace.

The search action budget defaults to 12. Invalid actions are logged and fed back to the model. Repeated rejection can stop the loop. If OCR has already been found, the controller can hand that evidence to the independent reviewer when the model stops making progress. Explicit unresolved or lack of OCR ends the search without an accepted match.

## 10. Translation-assisted candidate review

The first implementations expected the model to translate a possibly corrupted Hebrew phrase and match it to a list of English titles. This failed with unusual localized titles and with small OCR mistakes. Models also produced convincing explanations for unrelated dialogue when a production code suggested an episode.

The independent reviewer replays already collected observations. It groups adjacent, similar OCR reads into identified runs such as `T01`, preserves source times and confidence, and can include multiple same-frame lines. Each candidate title is considered independently. In the latest workflow, potential title runs are selected per fade window, and their observed localized text is translated into English without supplying the guide or code. This reduces the pressure to conform a translation to a known proposed answer.

In the reverse direction, the model independently proposes localized versions of the English guide titles in two requests, one direct and one reasoning-enabled. Those requests do not receive actual OCR. English-title observations can use the original guide title directly.

The comparison tool receives the proposed strings and actual OCR variants indexed by run ID. It reports the closest pairs, normalized character similarity, Levenshtein edit distance, edit similarity and explicit differences. Edit similarity is `1 − distance / length of longer normalized string`. String comparison provides reproducible evidence about differences while semantic review considers localization and meaning.

The reviewer assesses each nearby guide candidate, then chooses existing evidence IDs. The application resolves those IDs to actual guide entries and observed text. It checks that the final candidate and title-run pair were supported by independent review, and that the selected code came from actual acquisition evidence. It can return unresolved when validation fails.

This design combines two language directions with deterministic matching. For a Hebrew OCR string that is difficult to translate directly, bilingual candidates, near matches and individual character differences can reveal a plausible reading. Generated translations remain hypotheses. Short strings, incorrect generated aliases and semantically unrelated but similar text still require careful review.

## 11. Case study — Jeremiah: first deterministic success

The original positive example was *Jeremiah*, season 1 episode 3, **Man of Iron, Woman Under Glass**. A manually supplied search range of 03:30–05:00 encompassed the title near 04:01. English appeared in a large stylized font around the middle of the picture and a Hebrew localization in the bottom region.

The preserved baseline run on 9 December reports 91 sampled frames, 182 OCR calls and 74 text observations. It identified S01E03 with a ranking value of 0.959 and three supporting English frames. At 04:02 the two observed English lines were `MAN OF IROn,` and `Woman UndEr GlASS` with confidence around 0.75 and 0.73. The localized OCR was also partially readable, including `איש מברזל` (man of iron). This demonstrated that normalized multiline matching can succeed even on degraded, highly stylized text.

A later Jeremiah season 2 case was **S02E08 — Crossing Jordan**. The reference searched in the first six minutes matched around 335 seconds. The case required the bilingual title after the actual landmark, and the test expected `Crossing Jordan` and `לחצות את הירדן` on the same source frames. The successful saved investigation at 23:10 on 20 December reported both at 339.54 seconds. Raw English verification permits a similarity of 0.8 because the stylized font produces systematic substitutions.

An earlier run produced the wrong episode S02E09, Running on Empty, based on dialogue `זהו קולם של דניאל` (This is the voice of Daniel) from later frames. The model kept scanning and changed the answer. The subsequent four-call case specification made the intended process explicit: guide, reference match, English OCR, narrow Hebrew OCR. It illustrates the benefits of deliberate stopping criteria and corroboration close to the actual title.

Sources: `investigations/2026-12-09_21-34-08_baseline/story.md`, `investigations/2026-12-20_23-05-40-286572/trace.jsonl`, `investigations/2026-12-20_23-10-05-570600/trace.jsonl`, `tests/episode_cases/jeremiah_s02e08.json`.

## 12. Case study — The West Wing: black cards and bilingual verification

The season 2 example **S02E03 — The Midterms** contains a Hebrew title on black, near 296 seconds, in the lower third of the picture. The expected text is `בחירות אמצע התקופה`. Earlier broad scans returned fragmented Hebrew and ordinary dialogue, resulting in unresolved. Focused single-line recognition and dark-background filtering enabled readable OCR. A later report incorrectly cited 326 and 330 seconds as corroboration, despite these being far outside the title card. Independent narrow raw-frame verification was added to ensure the actual text appears on distinct frames.

The season 5 example **S05E12 — Slow News Day** contains a bilingual title card around 31 seconds. English is in the middle third, quoted Hebrew `יום חלש בחדשות` in the bottom third. An initial success reported corrupted Hebrew. A later run recorded the correct titles. Acceptance requires both titles on at least two identical source-frame timestamps. This makes unrelated English headlines or dialogue subtitles insufficient to satisfy the test.

Sources: `investigations/2026-12-20_19-21-26-291651/trace.jsonl`, `investigations/2026-12-20_19-26-24-665620/trace.jsonl`, `investigations/2026-12-20_20-32-49-601032/trace.jsonl`, `tests/episode_cases/west_wing_s02e03.json`, `tests/episode_cases/west_wing_s05e12.json`.

## 13. Case study — Angel: when a correct ID is supported by the wrong clue

The Angel recording was eventually identified as **S04E14 — Release**. The expected title is the quoted Hebrew word `שיחרור`. It is displayed over normal footage, and the title follows an opening reference image. The closing slate contains `4ADH14`.

Several runs demonstrate why episode identity alone is an inadequate evaluation metric.

| Run (20 Dec) | Reported outcome | Problem or result |
|---|---|---|
| 23:17 | Reference miss; intention to scan further | Landmark search failed and the investigation ended without a supported match. |
| 23:19 | Release, S04E14 | Correct ID with dialogue about games and a bad kid. The explanation inferred plot relevance while missing the actual title. |
| 23:22 | Calvary, S04E12 | Wrong ID based on repeated dialogue about a warm, soft place. |
| 23:23 | Release, S04E14 | Actual title `שיחרור` at 381.716 seconds. |
| 23:36 | Release, S04E14 | Actual title around 381.796 seconds and closing code `4ADH14`; both clues support the guide entry. |

The regression specification requires the actual localized title in the final answer and independent verification on distinct frames. The two-signal case searches the closing reference while masking the center third of its height, then OCRs the real code. It interprets code candidates within ±2 episodes. The opening scan seeks a visual reference, then examines the lower third for short quoted title text with temporal and raw OCR.

Angel batch experiments later demonstrated further difficulties. A reference may be missing, and cast-member names near the title may be misidentified as an episode title. Replay investigations evaluated candidate-first and translation-first reviews with Qwen3 models. The stored `reusable-review-01` answer for Habeas Corpses claimed that `תודה מאגף הגויה` was a direct idiomatic translation. Such a strained semantic explanation illustrates the remaining risk even after evidence IDs and code candidates are constrained. A review can link to real text while still interpreting it incorrectly.

Sources: `investigations/2026-12-20_23-19-47-248179/trace.jsonl`, `investigations/2026-12-20_23-22-13-850668/trace.jsonl`, `investigations/2026-12-20_23-36-50-033847/trace.jsonl`, `investigations/angel-barak-1329-improved/reusable-review-01/trace.jsonl`, `tests/episode_cases/angel_s04e14*.json`.

## 14. Case study — Buffy: Reptile Boy and the inadequacy of code-only answers

The initial Buffy cassette file `Buffy 3_00` has a Hebrew episode title over the video a few seconds after a fade, plus a production slate near the recording end. The answer established by the eventual investigation is **S02E05 — Reptile Boy**. The visible Hebrew title reads `נער הלטאה` (the lizard/reptile boy).

Early autonomous and planned runs showed how a model can seize on the closing code. One autonomous run returned Reptile Boy using code `5V05` and the fade time, without actual title OCR. The planned-v3 run selected the unrelated garbled OCR `הורצות לשגוע הקייזר והית` and invented a metaphorical connection between that phrase and the episode. The code suffix was being used to rationalize a weak title read.

The successful planned-v4 run preserved `נער הלטאה` at **235.424 s (03:55.424)**. The recorded batch result places the fade at **03:52.344** and raw closing code `SVOS`, normalized to `SV05`, at **42:18.072**. The independent semantic review compared the actual title with the canonical guide and confirmed the production-code neighborhood. This is a concrete visual-evidence investigation in which both clues can be independently inspected.

The Buffy regression tests require a real fade ending near black, a code in the last 20 seconds of actual duration, the true Hebrew OCR after the fade with multiple contributing source frames, a normalized suffix ending in 05, and an accepted S02E05 result. It also requires the independent review trace. This case provided a repeatable specification of successful acquisition as well as successful identification.

Sources: `investigations/buffy-fade-autonomous-v3/trace.jsonl`, `investigations/buffy-fade-planned-v3/trace.jsonl`, `investigations/buffy-fade-planned-v4/trace.jsonl`, `investigations/buffy-3-batch/results.json`, `tests/test_buffy_fade_workflow.py`.

## 15. Buffy batch results and translation experiments

The preserved initial Buffy cassette batch lists 11 files including alternate encodes of the same episode and a Simpsons recording. Seven file-level rows were marked identified and four unresolved. This is a historical batch report with a weak-match category, duplicated encodes and no independently measured ground truth for every row. It is informative about failure types and workflow, rather than a statistically valid benchmark.

| File group | Initial decision | Evidence and lesson |
|---|---|---|
| 3_00 | Reptile Boy, S02E05 | `נער הלטאה`, `SVOS` → `SV05`. |
| 3_01 | Halloween, S02E06 | `ליל כל הקדושים`, `SV06`, title at 02:47.860. |
| 3_02 | Lie to Me, S02E07 | `שקרים` (lies), code `5V07`, title at 03:56.041. A localization can differ from literal English. |
| 3_03 | Initially unresolved | `העידו האפל`, code `5V08`. The title likely corresponds to The Dark Age. |
| 3_04 | Initially unresolved | `SV09` found, but no qualifying near-black fade in the first five minutes. |
| 3_05 and two processed versions | What's My Line?: Part II, S02E10 | `מה התחום שלי`, code suffix 10. The report attributes part selection to the production code. Alternate encodes showed nearly identical title times. |
| 3_06 | Ted, S02E11, weak match | Very short Hebrew OCR `שד`; `SVII` → `SV11`. |
| 3_07 | Initially unresolved | `ביצים שרוחות`, `SVI2` → `SV12`. OCR was flawed and the title review did not initially accept it. |
| Simpsons file | Unresolved | No production-code pattern found in final 20 seconds. This provided a practical out-of-scope recording. |

Translation-assisted replay of three difficult cases (without decoding again) produced the following recorded decisions in `buffy-translation-review-v3`.

- **The Dark Age, S02E08.** `העידו האפל` compared with generated `העידן האפל` at character similarity 0.9. One replacement, ו to ן, made the expected meaning apparent. The model had previously struggled to interpret the noisy Hebrew directly.
- **Ted, S02E11.** One observed variant was `ד` compared with `טד`, similarity 0.667. Another variant was `שד`. Single-character errors have an outsized effect in two-character titles. This remains weaker title evidence than the Dark Age example.
- **Bad Eggs, S02E12.** `ביצים שרוחות` compared with suggested `ביצים רעות` at similarity approximately 0.818. The suffix 12 supports the candidate. The apparent character differences provide a hypothesis to check visually, especially because a garbled localized phrase can resemble several translations.

These examples explain the design of the bidirectional approach. Generating likely localized titles independently and then comparing characters can recover noisy evidence that direct semantic translation missed. Candidate review still needs actual observed text and sound interpretation. Replay makes it possible to compare prompting and retrieval strategies with the same underlying OCR evidence.

Sources: `investigations/buffy-3-batch/results.json`, `investigations/buffy-3-03-ocr-followup/`, `investigations/buffy-translation-review-v3/{04,09,10}/trace.jsonl`.

## 16. Season discovery: a major assumption fails

A later group of Buffy recordings was assumed to be from season 4. One autonomous run selected **S04E21 — Primeval** from production code `3A8B21`, citing the series name `באפי - ציידת הערפדים` (Buffy the Vampire Slayer) as if it were the episode title. A second run even reported a title and code associated with another guide context, including `4ADH14` and Covenant. This shows the danger of an unrestricted model combining context from the wrong program or forcing the requested season onto the evidence.

The investigation architecture was revised to discover the code, allow flexible format interpretation, retrieve the full show guide, and search candidate fades before independent title review. An eventual recorded decision for the first file was **S03E21 — Graduation Day: Part I**, supported by raw code `3A8B21` and localized OCR `יטקס הסיום חלק א` at a run near 357.96 seconds. The generated suggestion `יום הסיום: חלק א` had normalized similarity about 0.839 and edit distance 3. The words refer to an end/graduation ceremony and Part I. The same process later reviewed another recording with `3A8821` and `טקס הסיום חלק א` around 358.24 seconds, reaching the same episode decision.

Those recorded decisions explain the season-hint problem and why the code interpretation became a separate model task. They also show that a title can include several lines and contain the distinguishing installment designation in a variant beyond the shorter text used in the final summary.

Sources: `investigations/buffy-season4-autonomous/{01,02}/trace.jsonl`, `investigations/buffy-season4-one-by-one/01/trace.jsonl`, `investigations/buffy-season4-one-by-one/02-interactive-agent-v3/review-after-loop/trace.jsonl`.

## 17. What went wrong and what the project learned

| Failure | Cause and consequence | Resulting decision |
|---|---|---|
| Hard-coded absolute timestamps | Cold opens and taping differences shift a title. | Relative landmarks, bounded fallbacks, transition-guided windows. |
| Reference miss | The expected opening or slate image can differ across episodes or recordings. | Fade detection and reference-free slate OCR. |
| Black filter misses valid titles | Some titles are on moving footage. | Select mode according to actual layout, with unrestricted retries. |
| Hebrew OCR is fragmented | Text detection fails on noisy short title strings. | Tight/direct recognition, temporal glyph composites and OCR diagnostics. |
| Model treats persistence as title evidence | Dialogue and credits also persist. | Same-frame and temporal context, short standalone titles, semantic review. |
| False corroboration | A model claims repeat observations or uses overlapping composites. | Trace actual source times, raw-frame verification and evidence-linked tests. |
| Correct ID for wrong reason | Model is anchored by production code or expected title. | Require actual title text, independently generated translation comparisons and validated run IDs. |
| Continuing after finding evidence | Extra broad searches introduce irrelevant dialogue. | Case-specific call budgets, narrow verification, separate review action. |
| Rigid code pattern fails | Series and seasons use different formats; OCR confuses characters. | Discover actual slate candidates, preserve raw and normalized forms. |
| Code suffix treated as exact airing order | Production and broadcast sequences can differ. | Candidate neighborhoods and title corroboration. |
| User-provided season assumed true | Season 3 footage appeared in the season-4 group. | Full-show catalog and separate convention interpretation in discovery mode. |
| Direct translation of corrupted OCR fails | A single wrong letter changes meaning or produces nonsense. | Translate plausible guide titles independently and compare edit distances. |
| Model invents semantic connections | Expected answer pressures the interpretation of unrelated real text. | Candidate-by-candidate review and separate translation tasks. |
| Model requests invalid arguments or repeats searches | Small local model struggles with long multimodal-purpose structured prompts. | Small required-field schemas, application timestamp parsing and action validation. |
| Strict first fade search returns no candidates | Real VHS fades may be too fast or too bright. | Relaxed thresholds, denser sampling and multiple bounded search windows. |
| Title displayed on several lines | Single-line recognition or post-fade-only scan can truncate it. | Multiline modes, same-frame line grouping and a window spanning both sides of transitions. |

The design trajectory favors putting empirical measurements into explicit data structures. A model can suggest where to look and what language or interpretation to try. The application establishes what was actually observed, when it occurred and whether the observation supports the requested decision. Even with validation, semantic equivalence remains a challenging inference. The saved failures are valuable examples for evaluating additional improvements.

## 18. Logging, evidence and evaluation

The project saves `trace.jsonl` and a rendered `story.md`. The trace includes MCP startup, tool discovery, tool calls, structured responses, Ollama requests and responses, reasoning when enabled, validation feedback, search decisions and the final answer. It can contain incomplete investigations and errors. The story renderer makes these logs comprehensible for a human reviewer, without re-running the model or video.

Every actual OCR input can be saved as a PNG, including the attempts with no recognized text. For a direct single-line recognition, the recognizer crop is preserved, along with the corresponding full temporal composite when appropriate. Image paths and contributing timestamps link the output to evidence. Evidence saving can be disabled for a simple run. The original design also proposed a durable per-video evidence sidecar folder after host acceptance, with the result JSON and strongest images beside the recording. The observed implementation primarily retains investigations in run folders.

The test suite includes deterministic unit tests for normalization, fuzzy matching, OCR processing, video sampling, transition detection, guide parsing, MCP transport and the search controller. `tests/test_episode_search_agent.py` simulates a model and server to exercise a failed search followed by a different window, selection of actual landmarks and rejection of out-of-range actions. Offline tests can isolate programming behavior from OCR models, GPUs and the local LLM.

Opt-in real-recording tests specify the video, guide, operator instructions, expected ID, expected OCR text and independent verification. Expected results are used by tests and are not supplied to the model as hints. The harness checks both the answer and the evidence acquired in the trace. Narrow independent raw scans verify actual title text at distinct frames. Bilingual cases require shared source timestamps. The test harness can also replay a saved investigation trace and existing verification to avoid paying the acquisition cost again.

### Evaluation framework proposed by the project

Calibrate a season profile using a small number of marked episodes, then compare methods on separate held-out clips. The fixed pipeline, original tool loop and interactive agent should use identical recordings, catalogs, OCR engines, model settings where applicable and comparable OCR budgets. Suggested test conditions include expected titles, shifted titles, misleading dialogue, missing title footage, Hebrew-only and bilingual cards.

Measure correct IDs with valid evidence, wrong IDs, unresolved results, true title evidence coverage, decoded frames or duration scanned, OCR calls, tool calls, elapsed time and useful adaptive retries. Include evidence verification and negative cases to distinguish a lucky answer from a reliable identification. Keep alternate encodes grouped by source episode when calculating accuracy.

The repository contains real examples and regressions, but the comprehensive controlled cross-method evaluation envisioned in the design is still a proposed study. The results quoted in this document come from historical saved artifacts. No new real-video or model benchmark was run to prepare this retrospective.

## 19. Operational entry points

Run commands from the VidUtils repository using local videos, the appropriate OCR extractor and an installed Ollama model. Examples use PowerShell variables for the user-supplied values.

```powershell
# Simulated version of the end-to-end MCP conversation.
uv run --extra agent episode-agent --demo --model qwen3:8b

# Fixed baseline on an explicitly chosen window.
uv run --extra ocr search-episode-title $video data/jeremiah-season-1-titles.json --extractor ../video-subtitle-extractor --window 03:30 05:00 --region en:0,0.30,1,0.70 --region he:0,0.70,1,1 --interval 1 --evidence title-evidence.png

# General-purpose LLM tool loop.
uv run --extra agent --extra ocr episode-agent --video $video --guide https://epguides.com/Jeremiah/ --season 1 --extractor ../video-subtitle-extractor --instructions $description

# Structured acquisition and evidence review, flexible season/code discovery.
uv run --extra agent --extra ocr episode-planned-agent --video $video --guide https://epguides.com/BuffytheVampireSlayer/ --season 4 --extractor ../video-subtitle-extractor --instructions $description --discover-production --output investigations/example

# Re-render a saved investigation as a chronological story.
uv run --no-sync episode-investigation-story investigations/example/trace.jsonl

# Test the MCP agent without requiring a real recording.
uv run --extra agent pytest tests/test_episode_agent.py tests/test_episode_search_agent.py -q

# Opt into real-recording acceptance tests.
$env:VIDUTILS_RUN_REAL_EPISODE_TESTS = '1'
uv run --extra agent --extra ocr pytest tests/test_real_episode_investigations.py -q
```

A good investigation description specifies signals, where they appear, languages and visual characteristics, and possible production-code conventions. For example, a Buffy description can request an early fade search in the first eight minutes, Hebrew OCR in the bottom third around the fade, English production slate OCR at the end, and cross-reference with the full guide. A past code example describes a format rather than supplying the answer. A recording's filename and cassette number are useful for locating the file, not reliable identification evidence.

## 20. Current status and future directions

As of the snapshot, the repository demonstrates a working deterministic baseline, reusable OCR and classical CV probes, a general MCP agent, structured acquisition and independent review, and an interactive title-search controller. Several real examples have successful saved results. It has a developing regression suite that verifies evidence as well as identity. The most recent interactive and discovery changes are present in the working tree and may evolve further.

The remaining challenges include reliable localization of weak or unusual fades, multi-line titles, robust rejection of series logos and cast credits, differing guide numbering conventions, and semantically incorrect matches on weak OCR evidence. Other open design directions include persistent season profiles, player-style interactive MCP tools, a polished accepted-result sidecar workflow, cross-show evaluation on held-out examples, and improving the presentation of comparative metrics. Multi-episode and partially missing tapes would require a broader segmentation and identification design.

## 21. Suggested structure for a detailed presentation

The project is suitable for an approximately 20–25 slide technical presentation. The following sequence is an editorial outline using the preceding factual material.

1. **Episode Name Locator** — identify a television episode from a digitized tape.
2. **Real archive challenge** — filenames, uncertain metadata, forty-minute video, seconds of title evidence.
3. **Three clues** — recurring reference, localized title, closing production code.
4. **Timeline of the project** — deterministic prototype, video probes, MCP integration, structured acquisition, interactive search.
5. **System diagram** — Python host, local LLM, MCP, CV, OCR, guide and trace.
6. **Reference landmarks** — recurring images, relative time and shift-tolerant MSE.
7. **Fade detection** — luminance ramp plot, darkness and title-search window.
8. **Temporal glyphs** — diagram of multiple noisy frames and a persistent-stroke composite.
9. **Language-specific OCR** — English middle band, Hebrew lower band, direct recognition and multiline variants.
10. **Deterministic catalog matching** — normalization, ranked candidate, threshold and corroboration.
11. **Jeremiah baseline** — 91 frames, 182 OCR calls and the actual two-line title.
12. **MCP as a model-tool interface** — tool schema, action, real observation, next action.
13. **West Wing test** — black-card filtering, independent and bilingual confirmation.
14. **Angel failure** — compare correct ID with wrong dialogue against the successful true title reading.
15. **Production slate** — raw `4ADH14` or `SVOS`, normalized digits and approximate candidate neighborhood.
16. **Buffy Reptile Boy** — fade at 03:52, title at 03:55, code near 42:18.
17. **Translation and OCR recovery** — Dark Age before/after, character difference and similarity.
18. **Season assumption failure** — Primeval/season 4 claim versus the later Graduation Day Part I evidence.
19. **Structured model tasks** — code selection, convention interpretation, independent translations and title review.
20. **Interactive observe–decide–act loop** — bounded windows, actual landmark IDs, feedback and search budget.
21. **Evidence-linked acceptance** — raw data, valid guide entry, actual code and reviewed title-run ID.
22. **Batch experiments** — successes, unresolved cases, duplicate encodes and negative recording.
23. **Trace and evidence** — story excerpt, source timestamps, PNG inputs and reproducibility.
24. **Evaluation and limitations** — evidence correctness versus ID correctness, independent verification and held-out comparison.
25. **Conclusion** — the project illustrates how specialized deterministic tools and constrained language-model decisions can collaborate on a real visual reasoning task.

### Potential visual exhibits

- `data/buffy_s2_opening_01.png` and `data/buffy_s2_episode_number.png` illustrate the reference and production slate used in early examples.
- `data/Angel_before_subtitle.png` and `data/Angel_Producion_Code.png` illustrate an opening reference and variable code band.
- `data/buffy_s2_title_composite.png`, `data/buffy_3_04_title_wide.png`, `data/buffy_3_07_title_composite.png` and `data/buffy-transition-contact-sheet.jpg` are potential material for human inspection and presentation graphics.
- The saved successful Buffy `story.md` and its `evidence/` directory provide the actual process and recognizer inputs. The unsuccessful v3 trace illustrates semantic overreach.
- A simple chart can contrast the early baseline's 91 sampled frames and 182 OCR calls with a conceptual full-video scan. Actual comparative performance measurements require a controlled benchmark.

The images listed here are local file references and would need to be supplied to a presentation-building tool separately if actual screenshots are desired. The explanatory text and diagrams are sufficient to create a detailed presentation from this Markdown source alone.

## Source inventory

Primary repository documentation: `docs/episode-title-finder.md`, `data/subtitle-locations.md`, `pyproject.toml`.

Implementation: `episode_title_finder.py`, `search_episode_title.py`, `episode_agent.py`, `mcp/server.py`, `mcp/tools/episode.py`, `episode_planned_agent.py`, `episode_search_agent.py`, `episode_candidate_review.py`, `epguides.py`, `video_sampling.py`, `video_probes.py`, `locate_breaks.py`, `temporal_glyphs.py`, `ocr_diagnostics.py`, `episode_search_story.py`, `episode_investigation_story.py`.

Historical Git revisions: `3e44ed6`, `15f39b1`, `7581738`, `ea94485`, `19553f5`, `83da836`.

Verification specifications: `tests/episode_cases/`, `tests/test_real_episode_investigations.py`, `tests/test_buffy_fade_workflow.py`, `tests/test_episode_agent.py`, `tests/test_episode_search_agent.py`, `tests/test_episode_title_finder.py`, `tests/test_video_probes.py`, `tests/test_ocr_diagnostics.py`, `tests/test_epguides.py`.

Historical investigations are stored in `investigations/`, which is Git-ignored. The case studies reference the exact saved runs wherever practical. These are contemporary records of engineering attempts and results, while the test specifications describe the acceptance criteria. The retrospective incorporates both to document successful techniques and failures experienced along the way.
