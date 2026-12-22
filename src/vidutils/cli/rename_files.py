"""Renumber files by their trailing underscore-separated two-digit numbers."""

import argparse
import sys

from vidutils.core import rename_files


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
        plan = rename_files.plan_renames(args.files, args.start_from)
        source_width = max(len(str(source)) for source, _ in plan)
        if args.dry_run:
            for source, destination in plan:
                print(f"{str(source):<{source_width}} -> {destination}")
        else:
            print("Rename plan:", flush=True)
            index_width = len(str(len(plan) - 1))
            for index, (source, destination) in enumerate(plan):
                print(f"{index:>{index_width}}: {str(source):<{source_width}} -> {destination}", flush=True)
            rename_files.apply_renames(plan)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
