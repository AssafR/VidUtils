"""Download and cache an epguides.com episode list for the Episode Finder."""

import argparse
import json
import sys

from vidutils.episode import epguides


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("show", help="epguides show URL or directory name, e.g. Jeremiah")
    parser.add_argument("--season", type=int)
    parser.add_argument("--refresh", action="store_true", help="Download a fresh copy of the page")
    args = parser.parse_args(argv)
    try:
        result = epguides.load_epguides(args.show, args.season, refresh=args.refresh)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{'Cache hit' if result['cache_hit'] else 'Downloaded'}: {result['cache_file']}", file=sys.stderr)
    print(json.dumps(result["episodes"], ensure_ascii=False, indent=2))


def console_main():
    sys.stdout.reconfigure(encoding="utf-8")
    return main()


if __name__ == "__main__":
    raise SystemExit(console_main())
