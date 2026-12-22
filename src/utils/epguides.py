"""Compatibility launcher for epguides."""

from vidutils.cli.epguides import console_main as main


if __name__ == "__main__":
    raise SystemExit(main())
