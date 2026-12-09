"""Renumber files by their trailing underscore-separated two-digit numbers."""

import argparse
import glob
import os
from pathlib import Path
import re
import sys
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", required=True, help="Quoted wildcard selecting files to rename")
    start_group = parser.add_mutually_exclusive_group()
    start_group.add_argument("--start_from", type=int, help="Starting number (default: 0)")
    start_group.add_argument("--start_from_1", dest="start_from", action="store_const", const=1,
                             help="Start at 01 instead of 00")
    parser.set_defaults(start_from=0)
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without renaming")
    args = parser.parse_args(argv)
    try:
        plan = plan_renames(args.files, args.start_from)
        source_width = max(len(str(source)) for source, _ in plan)
        if args.dry_run:
            for source, destination in plan:
                print(f"{str(source):<{source_width}} -> {destination}")
        else:
            print("Rename plan:", flush=True)
            index_width = len(str(len(plan) - 1))
            for index, (source, destination) in enumerate(plan):
                print(f"{index:>{index_width}}: {str(source):<{source_width}} -> {destination}", flush=True)
            apply_renames(plan)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
