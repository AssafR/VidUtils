"""Preview or delete duplicate reference images before scanning videos."""

import argparse
import glob
import math
from pathlib import Path

from vidutils.breaks import deduplicate_references
from vidutils.breaks.locate_breaks import (
    DEFAULT_MAX_PIXEL_SHIFT,
    DEFAULT_MSE_THRESHOLD,
    prepare_reference,
    update_reference_stats,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="append", required=True,
                        help="Reference image path or quoted wildcard. Repeat as needed.")
    parser.add_argument("--threshold", type=float, default=DEFAULT_MSE_THRESHOLD,
                        help=f"Maximum MSE in both directions (default: {DEFAULT_MSE_THRESHOLD:g}).")
    parser.add_argument("--max-pixel-shift", type=int, default=DEFAULT_MAX_PIXEL_SHIFT)
    parser.add_argument("--no-bounded-normalize-luminance", action="store_true")
    parser.add_argument("--reference-stats", type=Path,
                        help="Existing scan usage JSON to update after deletion.")
    parser.add_argument("--delete", action="store_true",
                        help="Permanently delete duplicates. The default previews only.")
    args = parser.parse_args(argv)
    if not math.isfinite(args.threshold) or args.threshold < 0:
        parser.error("--threshold must be finite and non-negative")
    if args.max_pixel_shift < 0:
        parser.error("--max-pixel-shift must be non-negative")

    references: dict[Path, None] = {}
    for pattern in args.reference:
        literal = Path(pattern)
        paths = [literal] if literal.is_file() else [
            Path(name) for name in sorted(glob.glob(pattern))
        ]
        files = [path for path in paths if path.is_file()]
        if not files:
            parser.error(f"No reference files found for {pattern}")
        for path in files:
            if path.is_symlink():
                parser.error(f"Symbolic links are unsupported: {path}")
            references[path.resolve()] = None

    paths = list(references)
    print(
        f"Found {len(paths)} reference file(s). "
        f"Comparing with MSE threshold {args.threshold:g}.",
        flush=True,
    )
    if len(paths) < 2:
        print("At least two distinct reference paths are needed to find duplicates.")

    def signature(path: Path) -> tuple[int, int, int, int]:
        info = path.stat()
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns

    signatures = [signature(path) for path in paths]
    prepared = [prepare_reference(path, args.max_pixel_shift) for path in paths]
    duplicates = deduplicate_references.find_duplicates(
        prepared, args.threshold, not args.no_bounded_normalize_luminance,
        show_progress=True,
    )
    for duplicate, retained in duplicates:
        print(f"Duplicate: {paths[duplicate]}\n      Keep: {paths[retained]}")
    if args.delete and duplicates:
        if args.reference_stats is not None:
            update_reference_stats(args.reference_stats)
        for duplicate, retained in duplicates:
            source, survivor = paths[duplicate], paths[retained]
            if signature(source) != signatures[duplicate] or signature(survivor) != signatures[retained]:
                parser.error(f"Reference changed during comparison: {source} or {survivor}")
            source.unlink()
            print(f"Deleted: {source}", flush=True)
            if args.reference_stats is not None:
                update_reference_stats(
                    args.reference_stats, merges=[(str(source), str(survivor))],
                )
    print(f"{len(duplicates)} duplicate(s) {'deleted' if args.delete else 'found'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
