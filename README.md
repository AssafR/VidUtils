# VidUtils
Experiments with video processing.

For reference-image break detection, see [the break detection guide](CUT_BREAKS.MD).
`locate_breaks.py` uses the decoded Y (luma) plane for grayscale matching
when supported. Use `--use-bgr` for BGR-derived grayscale with a converter
reused across frames.

## Renumber files

Use a quoted wildcard to renumber the trailing underscore-separated two-digit
numbers in filenames, sorting by their numeric sequence:

```powershell
uv run rename_files.py --files "Cassette China Beach Ep 25-32_*.mkv" --start_from_1 --dry-run
uv run rename_files.py --files "Cassette China Beach Ep 25-32_*.mkv" --start_from_1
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
