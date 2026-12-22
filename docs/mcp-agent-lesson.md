# Teaching MCP and agent design with the Episode Finder

## Learning objectives

- Define tools with precise inputs, structured observations and explicit error handling.
- Discover an MCP server's tool schemas and call a tool through the actual MCP protocol.
- Build a model-driven loop that chooses its next search using received evidence.
- Separate deterministic machine vision and text matching from linguistic reasoning.
- Validate arguments, preserve evidence, prevent repeated actions and handle missing signals.

The [lesson simulator](../src/vidutils/episode/episode_lesson_simulator.py) represents fictional recordings using prepared fade and OCR observations. It requires neither actual recordings nor OCR models. The real search controller in [episode_search_agent.py](../src/vidutils/episode/episode_search_agent.py) uses the same MCP-style tool contracts as it does during a real investigation. The actual character-comparison and production-code ranking functions are reused.

The deterministic tests substitute a scripted model for Ollama. Its decisions are driven by assertions about the observations it receives. This makes the expected sequence repeatable and allows students to isolate errors in the application, tools or loop. A separate exercise runs the same simulator with a real local LLM.

## Exercise sequence

Run the entire lesson from the project root.

```powershell
uv run --extra agent pytest tests/test_episode_agent_lesson.py -vv
```

To run one exercise, filter by its number, for example:

```powershell
uv run --extra agent pytest tests/test_episode_agent_lesson.py -k lesson_04 -vv
```

| Exercise | Scenario | Learning outcome |
|---|---|---|
| 01 | Direct MCP tool discovery and OCR | Read a tool schema, call it over stdio and inspect timestamped text and confidence. |
| 02 | One fade and a readable title | An agent must derive the title window from the returned landmark. |
| 03 | The preferred time window contains no fade | Use an empty result to select a different window. |
| 04 | A series title appears at the first landmark | Real OCR can be irrelevant. Inspect another landmark before deciding. |
| 05 | Temporal OCR produces garbled text | Change OCR preprocessing in response to an observation. |
| 06 | No episode-title text is observed | Return unresolved rather than invent an episode. |
| 07 | Invalid timing and repeated OCR calls | Validate actions, feed back errors and hand collected evidence to review when the loop stalls. |
| 08 | A closing code and a Hebrew title with an OCR error | Select actual code candidates, compare translations by edit distance, and reject unsupported episode/code/title selections. |

### Exercise 01 — MCP tool contracts

Open `test_lesson_01_discover_a_tool_and_read_an_observation` in the [lesson tests](../tests/test_episode_agent_lesson.py). It starts a real MCP server process, initializes an MCP client, lists the available tools and discovers the `scan_text` input schema. It calls the tool for a known three-second interval and receives two Hebrew lines with their timestamp and confidence.

Follow the corresponding `@server.tool()` method in `make_lesson_server`. Notice what the tool needs to perform its work (time bounds, region and language) and what it returns (observations, confidence, budget and simulated status). The tool has no episode-identification logic.

### Exercises 02–05 — From a fixed search to an agent loop

Open [episode_search_agent.py](../src/vidutils/episode/episode_search_agent.py), beginning with `search_title_as_agent`. Each iteration follows the same steps:

```mermaid
flowchart TD
    A[Current search state] --> B[Qwen chooses next action]
    B --> C[Qwen supplies required action arguments]
    C --> D{Application validates action}
    D -->|Valid search| E[MCP executes search or OCR]
    E --> F[Record observations and update state]
    F --> A
    D -->|Invalid| G[Record error and provide feedback]
    G --> A
    B -->|Ready to review| H[Independent evidence review]
    B -->|Unresolved| I[Stop with missing evidence]
```

The model receives the allowed search range, previously attempted windows, actual landmark IDs, OCR observations and remaining budget. It first chooses a task, then provides the task-specific arguments. The application converts timestamps, validates the referenced landmark and invokes MCP. It records the result before the next request.

In exercise 03, the first search covers 03:00–06:00 and finds no landmark. The model responds to that result by choosing 00:00–03:10. The application does not select the second search window for it.

In exercise 04, both fades are detected. The first OCR contains the series logo, while the second contains a fictional episode title and a part marker. The model stand-in reads the actual result and selects the other landmark.

In exercise 05, the time window is kept the same but the model changes from temporal OCR to raw-frame OCR. This isolates one search decision and demonstrates how preprocessing can be selected based on evidence.

### Exercises 06–07 — Failure handling and bounded autonomy

The search loop has an action budget and MCP has a separate OCR budget. A tool error, empty result and unsupported conclusion have different meanings and should be reported separately.

Exercise 06 shows a valid search in which the evidence is absent. The model chooses an unresolved result. Exercise 07 sends an invalid time window, observes the validation feedback, and then uses a valid window. It repeats an identical OCR request after obtaining the title. The application prevents duplicate work and passes the existing evidence to the independent reviewer when the search loop no longer makes progress.

The essential design principle is that the agent can choose a search strategy, while the application controls which actions and arguments are valid. This allows the model to explore without inventing source observations or consuming unlimited resources.

### Exercise 08 — Evidence and decisions

The final exercise combines several tools. MCP returns actual simulated slate candidates; Qwen selects one raw code and separately interprets its numbering convention. The real production-code tool obtains a neighborhood of fictional guide entries. The proposed title translation is compared with an OCR text containing one character error using the real MCP fuzzy comparison function.

The last step uses the evidence checks in [episode_candidate_review.py](../src/vidutils/episode/episode_candidate_review.py). The application rejects an example code that was absent from the OCR and rejects an episode/title pair that did not pass independent review. It resolves the accepted IDs to the original observations and guide entry. The generated translation remains a proposed interpretation, preserving the actual OCR text.

## Run an interactive exercise with Qwen3:8b

The simulator can also be used with the real local model rather than the deterministic stand-ins. Make sure Ollama is running and `qwen3:8b` is installed, then run:

```powershell
uv run --extra agent episode-lesson-simulator --scenario direct --model qwen3:8b --output investigations/lesson-direct
```

Available scenarios are `direct`, `window_miss`, `competing_landmarks`, `ocr_refinement` and `missing_title`. Select a new output directory for each run so the communication log remains intact.

Inspect `trace.jsonl` for the complete communication and `story.md` for the search sequence. These interactive exercises test the title search stage only; it ends when Qwen requests an episode review or stops unresolved. The automated final exercise separately demonstrates production-code comparison and guarded episode selection. Unlike the scripted tests, real Qwen may choose inefficient or unsuccessful actions. Review its actual decisions before changing the prompt or the tool interface.

In a live Qwen3:8b verification of the introductory scenario, the model located the simulated landmark, recovered both title lines at 103 seconds, and requested an evidence review. In an earlier missed-window run it repeatedly proposed an already searched interval, so the application rejected the duplicate actions and ended unresolved. Both outcomes are instructive. The deterministic exercise establishes how a valid adaptive sequence works; the live exercise reveals where the model struggles to make that sequence itself.

To host the simulator as a standalone MCP stdio server:

```powershell
uv run --extra agent episode-lesson-simulator --scenario ocr_refinement --stdio
```

Use this command as the server entry point in an MCP client or inspector. The client can discover and invoke the same tools used by the lesson tests.

## Follow-up student exercises

1. Change the simulated fade timestamp and see whether the agent's chosen search windows adapt.
2. Add a high-confidence but misleading credit line. Discuss why OCR confidence is different from relevance.
3. Compare a correct two-line title with a single-line observation missing its part number. Discuss what the evidence can establish.
4. Introduce a code-like OCR error and compare how edit distance and character similarity respond to short and long strings.
5. Run the same real-model simulation several times with different search descriptions. Compare the number of tool calls, invalid actions and whether the agent reaches an evidence review.

The fictional inputs make every exercise easy to reproduce. Real-video regression tests are still needed to evaluate the quality of fade detection, OCR and episode identification on the source material.
