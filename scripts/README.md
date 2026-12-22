# Windows video repair scripts

The `.cmd`, `.bat` and `.ps1` video repair scripts are kept together here.
From the repository root, run:

```powershell
.\scripts\fix_video_file.cmd input.ts
```

Python utility launchers are in [`src/utils/`](../src/utils/). For example:

```powershell
uv run src/utils/trim_padding.py input.mkv --dry-run
uv run trim-padding input.mkv --dry-run
```

For Python implementations, see [`src/vidutils/`](../src/vidutils/).
