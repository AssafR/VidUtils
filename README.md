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

### Local cassette regression tests

Set `VIDUTILS_CAPTURE_DIR` to the folder containing the original captures and
the two existing segments listed below. The tests skip when the variable is
unset. Once enabled, missing or ambiguous matches fail the tests.

```powershell
$env:VIDUTILS_CAPTURE_DIR = 'F:\path\to\2024-Raw'
uv run python -m pytest -q tests/test_local_captures.py
```

| Required filename ending | Regression check |
| --- | --- |
| `* 34 NTSC.mkv` and `* 34 NTSC_001_720x480_NTSC.mkv` | Preserve AAC access points and keep both channels after a switch from left to right |
| `* 05 - *Bar Mitzvah.mp4` | All 46,222 MP2 audio packets survive the MP4 to MKV copy byte-for-byte |
| `_20240813_20102200_005_720x576_PAL.mkv` | 25 fps playback |
| `_20240813_20102200_006_720x480_NTSC.mkv` | 29.97 fps playback despite a misleading header |
| `_20240814_15201640.ts` | PAL to NTSC switch and damaged AAC packets |
| `_20240812_19202100.ts` | Byte-for-byte preservation of MP2 packets |

The suite reads the MKV files directly and splits the full MP4 in pytest's
temporary directory (allow 1 GB of free space). It scans and splits the first 90,000
transport packets of each TS file in pytest's temporary directory. It also
scans the complete birthday capture to locate the corrupt picture near EOF.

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

Scanning and splitting show a live progress bar on stderr with the decoded
frame count, current dimensions, elapsed time and number of segments found.
The count starts at one and increases at every change, including a return
to a previous size. The ETA uses the video or
container duration, falling back to a known frame count. Damaged timestamps can
skew the estimate. Use `--no-progress` to hide the bar. Python callers can pass
`progress=True` to `scan` or `split`.

The counters accumulate across all parts. **V** counts decoded pictures
accepted for copying and pictures dropped while waiting for a usable keyframe.
Video errors count rejected packets. The decoder cannot tell how many pictures
were lost. **A** counts original audio packets copied, packets rejected or
skipped at cuts, and extra copies of previous packets used to fill gaps.
A timestamp gap alone adds no known drops. For PCM, each copied slice counts
once and inserted silence is measured in samples. Dry runs show planned video
counts and skip audio inspection.

On narrower terminals, `V c=98 d=2 e=1 A c=165 d=1 r=1` means 98 pictures
copied, two skipped, one video error, 165 audio packets copied, one dropped
and one repeated. Scans use `p` for planned and `sil` counts silence samples.

The splitter decodes pictures to find every width or height change, then
copies the original compressed video into separate MKV files. Video encoding
is disabled throughout, including during audio repair. A return to an earlier
size starts another part.

Each part starts at the first usable keyframe in its run. Pictures before it
and their matching audio are skipped. If a run has no usable keyframe, its
part number is reserved and no file is created. A one-picture run can be kept
when that picture is a keyframe. Use `--dry-run` to review the cuts. The JSON
report tracks decoded source ranges, `skipped_frames`, `copy_start_seconds`,
`video_codec` and the number of video packets muxed. Skips give exit 1.
An unsupported codec or an opening that fails independent decoding stops
the operation. There is no fallback video encoder.

For example, `Tape 28_001_720x576_PAL.mkv` and `Tape 28_002_720x480_NTSC.mkv` can each
be opened in `vhs-review` or processed separately with `vhs-convert`.
For 704- or 720-pixel widths, the suffix identifies 576-line (PAL) and 480-line
(NTSC) captures by size alone. Check cadence independently. Other rasters end
with their dimensions, for example `Tape 28_003_640x480.mkv`. Use
`--prefix` to change the stem. Existing files are protected. A failed run
leaves earlier completed clips available. Use a fresh directory for a rerun.

The splitter uses PyAV and the FFmpeg libraries. It can change packet framing
and timestamps for Matroska while keeping the encoded picture data intact.
The splitter copies the first audio track in its original codec. Some MP4 files
select an MP3 decoder for MP2 audio. The splitter checks the first successfully
decoded packet's MPEG layer and labels Layer II audio as MP2 in the MKV.
AAC stays AAC, and PCM keeps its source sample format. Container framing
may change (for example, AAC transport headers are removed in MKV). The
decoder checks packet integrity. Neither stream has an encoder fallback.
Additional streams, chapters and subtitles are omitted.

### Audio timing and damaged packets

* A compressed packet belongs to the part containing its start time. If
  a packet straddles a cut, the next part can start with an audio offset of
  up to one packet (24 ms for 48 kHz MP2). PCM can be split at a sample.
* Adjacent source timestamps determine gaps. Comparing every packet to a
  running sample count can mistake ordinary long-term clock drift for a reset.
  Tape 34 had continuous MP2 through the entire 80 minutes, although that
  accumulated difference reached 1.011 ms after only 6:58.
* When two reliable timestamps bracket lost MP2, AAC or AC-3 packets, the
  splitter repeats the last good packet for each whole missing slot, allowing
  1 ms of timestamp rounding. This can sound like a brief loop or buzz. The
  next valid packet keeps its source time. Fractional remainders and other
  compressed codecs retain the timestamp gap. Signed and floating-point PCM
  gaps get zero-valued samples directly.
* Check `audio_decode_errors` in the JSON report. Each part lists
  `audio_codec`, `audio_packets`, `repeated_audio_packets`, `repeated_audio_seconds`,
  `silence_samples` and `silence_seconds`. A late start or missing tail has
  only one timing anchor, so its offset is reported. A genuine backwards
  clock reset leaves the rest of the video without aligned audio. Check
  `unresolved_audio_start` for the affected time. Dry runs scan video only.

Frame ranges are zero-based with an exclusive end. Source times are seconds.
The next picture's presentation timestamp defines the cut for both video and
audio. Each file starts a local clock with millisecond precision. Repeated, missing or
backward times are interpolated to the next usable timestamp within 16 pictures.
Without an anchor the fallback is the last usable short interval, decoded
duration or 40 ms. The final picture's end is estimated. A damaged clock can
misplace audio. Review JSON warnings, audio offsets and end differences in
seconds. A reported frame rate can be misleading. The scanner uses decoded
dimensions and retains every returned picture, including marked corrupt frames.
Both `vhs-segment` and `trim-padding --split-on-resolution-change` keep usable
parts after packet loss. A missing picture can delay a detected switch.

For example, `Corrupt video at frame 120679 (part 01:20:27.143)` gives the
zero-based decoded frame number across the input and the seek time within the
part. Consecutive affected frames share one inclusive range. Times marked
`source clock` use input timestamps, including any initial offset. The CLI
shows up to five ranges per issue per part. Use `--report report.json` for all
ranges under `segments[].issues`. Their times are in source seconds. The last
picture's duration is estimated because there is no following timestamp.
Audio start and end warnings compare the two track boundaries independently.

Exit 1 flags decoding damage and
exit 2 indicates a failed operation. Trim verifies that the scan and split agree
on every boundary before publishing mixed parts.

Python callers can use `vidutils.vhs.mixed_video.scan(path)` or
`vidutils.vhs.mixed_video.split(path, output_dir="parts")`. Both return a
dictionary with an ordered list of Segment records under `segments`.

### Future option: remove a damaged interval from both tracks

**Proposal only.** Today, `vhs-segment` keeps the source timeline through
recoverable video damage. If the decoder rejects a picture, a player may hold
the preceding picture while audio continues. A damaged reference picture can
also affect later pictures. Replaying the previous compressed video packet can
apply motion changes against the wrong references.

An opt-in mode could remove a visibly damaged stretch from a recording, even
when its resolution stays constant. The tradeoff is losing good sound and
potentially several seconds of usable picture to get a clean restart.

1. **Find safe video boundaries.** End the retained section where its pictures
   can still decode with the available references. Resume at a verified
   independent picture, such as an H.264 IDR. The next P-picture can still
   refer to the damaged picture. Check decoding across the join, including
   reordered pictures.
2. **Cut by presentation time.** Remove the same source interval from both
   tracks. At 25 fps a picture lasts 40 ms, while one 48 kHz MP2 packet lasts
   24 ms. Removing one of each would introduce 16 ms of sync error per cut.
   Keep compressed packets whole and record any boundary offset. PCM can be
   cut at a sample boundary.
3. **Close the gap once.** Shift subsequent audio and video timestamps by
   the same removed duration. Stream-copy both tracks. If timestamps or
   decoder references cannot establish a safe cut, keep the existing timing
   and flag the interval for review.

Before enabling this mode, show the proposed source intervals and the amount
of picture and sound that would be lost in a dry run. Test repeated dropouts
with a visible motion cue and matching sound before and after each join.
Verify that offsets do not accumulate and retained packets remain unchanged.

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
