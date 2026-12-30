# VidUtils
Experiments with video processing.

For reference-image break detection, see [the break detection guide](docs/cut-breaks.md).
The `locate-breaks` command uses the decoded Y (luma) plane for grayscale matching
when supported. Use `--use-bgr` for BGR-derived grayscale with a converter
reused across frames.

## Running utilities

Install the project environment with `uv sync --inexact`, then run a named command:

```powershell
uv run trim-padding input.mkv --dry-run
uv run locate-breaks --help
```

From another directory, specify the project path:

```powershell
uv run --project C:\Users\Assaf\program\VidUtils trim-padding input.mkv --dry-run
```

For episode-agent and OCR utilities, install the relevant extras with
`uv sync --inexact --extra agent --extra ocr`.

The registered commands are listed in `[project.scripts]` in
[`pyproject.toml`](pyproject.toml). Directly runnable Python launchers live in [`src/utils/`](src/utils/).
They delegate to the installed package. Windows repair scripts live in
[`scripts/`](scripts/). Existing absolute paths to former root scripts must
be updated to use their new locations.

```powershell
uv run src/utils/trim_padding.py input.mkv --dry-run
.\scripts\fix_video_file.cmd input.ts
```

Implementations live in `src/vidutils/`, grouped by feature. Command-line
interfaces live in `src/vidutils/cli/`. For example and experiment scripts, run `uv run examples/modern_decode_example.py input.mkv` or
`uv run experiments/test_file.py input.mkv` from the project directory.
Notebooks are in `notebooks/`, automated tests are in `tests/`, and the saved
metrics and reference-image samples are in `data/samples/`.

## Split a recording at every resolution change

To remove padding first and split only when the retained dimensions change,
run [`uv run trim-padding "Tape 28.mkv" --split-on-resolution-change`](docs/content-trim.md#split-only-when-the-retained-video-changes-size).
One resolution keeps the usual stream-copied `Tape 28_trimmed.mkv`.

Run either command independently. The preview scans the entire video and writes
only the requested JSON. The second command writes the clips in one pass.

```powershell
uv run vhs-segment "Tape 28.mkv" --dry-run --report scan.json
uv run vhs-segment "Tape 28.mkv" --output-dir parts --report cuts.json
```

Each consecutive run of equal decoded width and height becomes its own file,
including one-frame changes. A return to an earlier size starts another file.
For example, `Tape 28_001_720x576_PAL.mkv` and `Tape 28_002_720x480_NTSC.mkv` can each
be opened in `vhs-review` or processed separately with `vhs-convert`.
For 704- or 720-pixel widths, the suffix identifies 576-line (PAL) and 480-line
(NTSC) captures by size alone. Check cadence independently. Other rasters end
with their dimensions, for example `Tape 28_003_640x480.mkv`. Use
`--prefix` to change the stem. Existing files are protected. A failed run
leaves earlier completed clips available. Use a fresh directory for a rerun.

The splitter uses PyAV and FFmpeg libraries. FFV1 preserves decoded pictures at
their native size, including both fields. Allow space for large lossless files.
The first audio track is decoded to 32-bit PCM with its original channels and
sample rate. Additional streams, chapters and subtitles are omitted. Check
pixel aspect and field order before delivery, particularly on anamorphic tapes.
Choose crop, deinterlacing and cadence separately for each file.

Frame ranges are zero-based with an exclusive end. Source times are seconds.
The next picture's presentation timestamp defines the cut for both video and
audio. Each file starts a local clock with millisecond precision. Repeated, missing or
backward times are interpolated to the next usable timestamp within 16 pictures.
Without an anchor the fallback is the last usable short interval, decoded
duration or 40 ms. The final picture's end is estimated. A damaged clock can
misplace audio. Review JSON warnings, audio offsets and end differences in
seconds. A reported frame rate can be misleading. The scanner uses decoded
dimensions and retains every returned picture, including marked corrupt frames.
Exit 1 flags decoding damage and exit 2 indicates a failed operation.

Python callers can use `vidutils.vhs.mixed_video.scan(path)` or
`vidutils.vhs.mixed_video.split(path, output_dir="parts")`. Both return a
dictionary with an ordered list of Segment records under `segments`.

## Package layout

- `core/`: shared decoding, video sampling, time and path handling, and file renaming.
- `trimming/`: padding and noise detection, trimming, and boundary inspection.
- `breaks/`: reference matching and cutting video blocks.
- `crop/`, `audio/`, `vhs/`: crop detection, audio analysis, and VHS conversion and review.
- `episode/`: episode recognition, OCR, video probes, and agents.
- `mcp/`: MCP server construction and feature-specific tool registration, including the simulated lesson tools.
- `cli/`: command-line argument parsing and orchestration.

Import processing functions from their qualified package modules. For example,
`from vidutils.trimming.trim_padding import find_content_range`.

## Documentation naming

Use lowercase kebab-case with the `.md` extension for documentation files.
Keep conventional names such as `README.md` and `CHANGELOG.md`.

## Renumber files

Use a quoted wildcard to renumber the trailing underscore-separated two-digit
numbers in filenames, sorting by their numeric sequence:

```powershell
uv run rename-files --files "Cassette China Beach Ep 25-32_*.mkv" --start_from_1 --dry-run
uv run rename-files --files "Cassette China Beach Ep 25-32_*.mkv" --start_from_1
```

For example, `_00`, `_01_00`, `_01_01`, and `_02` become `_01`, `_02`,
`_03`, and `_04`. Use `--start_from 12` to start at `12` instead; without
either starting option, numbering starts at `00`.
All matched files must have a trailing numbered sequence before their final
extension. The script refuses existing unrelated destinations and sequences
that exceed `99`. It requires hard-link support on the files' filesystem.
If an error interrupts renaming, check the reported staging directories and
the printed plan before manually recovering any files; staged filenames are
the corresponding numbered plan entries.
