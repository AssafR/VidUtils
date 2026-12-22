"""Renumber files by their trailing underscore-separated two-digit numbers."""

import glob
import os
from pathlib import Path
import re
import tempfile


NUMBER_SUFFIX = re.compile(r"((?:_[0-9]{2})+)$")


def path_key(path: Path) -> str:
    return os.path.normcase(os.path.abspath(path))


def plan_renames(pattern: str, start: int) -> list[tuple[Path, Path]]:
    if start < 0:
        raise ValueError("The starting number must be nonnegative")
    paths = [Path(name) for name in glob.glob(pattern)]
    if not paths:
        raise ValueError(f"No files match {pattern!r}")

    numbered = []
    for path in paths:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Not a regular file, or is a symbolic link: {path}")
        match = NUMBER_SUFFIX.search(path.stem)
        if match is None:
            raise ValueError(f"Missing trailing two-digit number sequence: {path}")
        numbers = tuple(int(part) for part in match.group().split("_")[1:])
        numbered.append((numbers, path, match.start()))

    if start + len(numbered) - 1 > 99:
        raise ValueError("The sequence would exceed two digits (99)")

    numbered.sort(key=lambda item: (item[0], path_key(item[1])))
    plan = [
        (path, path.with_name(f"{path.stem[:suffix_start]}_{number:02d}{path.suffix}"))
        for number, (_, path, suffix_start) in enumerate(numbered, start)
    ]
    sources = {path_key(source) for source, _ in plan}
    destinations: set[str] = set()
    for _, destination in plan:
        key = path_key(destination)
        if key in destinations:
            raise ValueError(f"Multiple files would be renamed to {destination}")
        destinations.add(key)
        if key not in sources and os.path.lexists(destination):
            raise ValueError(f"Destination already exists: {destination}")
    return plan


def apply_renames(plan: list[tuple[Path, Path]]) -> None:
    staging_dirs: dict[Path, Path] = {}
    staged: list[tuple[int, Path, Path, Path]] = []
    source_width = max(len(str(source)) for source, _ in plan)
    index_width = len(str(len(plan) - 1))
    try:
        for index, (source, destination) in enumerate(plan):
            if source == destination:
                continue
            parent = source.parent
            if parent not in staging_dirs:
                staging_dirs[parent] = Path(tempfile.mkdtemp(prefix=".renumber-", dir=parent))
            temporary = staging_dirs[parent] / str(index)
            source.rename(temporary)
            staged.append((index, source, temporary, destination))

        for index, source, temporary, destination in staged:
            # Linking first prevents replacing a file that appears after the preflight check.
            os.link(temporary, destination)
            temporary.unlink()
            print(f"{index:>{index_width}}: {str(source):<{source_width}} -> {destination}", flush=True)
    except OSError as exc:
        locations = ", ".join(str(path) for path in staging_dirs.values())
        raise OSError(
            f"Renaming stopped: {exc}. Some files may already have been renamed. "
            f"Check these staging directories for remaining files: {locations}. "
            "Staged filenames correspond to the numbered entries in the printed plan."
        ) from exc
    for directory in staging_dirs.values():
        directory.rmdir()
