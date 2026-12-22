"""Compatibility launcher for vhs_convert."""

from vidutils.cli.vhs_convert import main as main


if __name__ == "__main__":
    raise SystemExit(main())
