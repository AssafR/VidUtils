# Windows scripts

To make VidUtils commands available in your current CMD session, run:

```cmd
call scripts\add_vidutils_to_path.bat
trim-padding input.mkv --dry-run
```

You can also call the batch file by its absolute path from another directory.
The PATH change lasts until the CMD session closes.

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
