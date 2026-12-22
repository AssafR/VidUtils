"""Desktop review tool for VHS crop, cadence, and FFmpeg parameters."""

import argparse
import sys
import tkinter as tk

from vidutils.vhs import vhs_review_app


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--non-interactive" in argv:
        from vidutils.cli.vhs_convert import main as convert

        argv.remove("--non-interactive")
        return convert(argv, review_defaults=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--non-interactive", action="store_true",
                        help="Print FFmpeg plans for paths or wildcards without opening the app")
    parser.add_argument("video", nargs="?", default="", help="Prefill the source video path")
    args = parser.parse_args(argv)
    root = tk.Tk()
    vhs_review_app.ReviewApp(root, args.video)
    root.mainloop()


if __name__ == "__main__":
    raise SystemExit(main())
