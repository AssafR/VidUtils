"""Compare fixed pairing and 3:2-like repeat evidence in probe CSVs."""

import argparse

import numpy as np


def summarize(path, motion_floor):
    columns = ("frame", "within", "top_first_cross", "bottom_first_cross",
               "even_delta", "odd_delta")
    trace = np.genfromtxt(path, delimiter=",", names=True)
    frame, within, top, bottom, even, odd = (trace[key][1:] for key in columns)
    scores = np.column_stack((within, top, bottom))
    motion = np.maximum(even, odd) >= motion_floor
    best = scores.argmin(axis=1)
    repeat = motion & (np.minimum(even, odd) < 0.5 * np.maximum(even, odd))
    parity = np.where(even < odd, 1, 2)
    labels = np.where(repeat, parity, 0)

    # A clean 3:2 control repeats alternating parity at offsets 0 and 2
    # modulo five frames. Try both parity orders and every phase.
    frame = frame.astype(int)
    patterns = []
    for phase in range(5):
        phase_index = (frame - phase) % 5
        for first in (1, 2):
            patterns.append(np.where(phase_index == 0, first,
                                     np.where(phase_index == 2, 3 - first, 0)))

    print(f"{path}: {len(trace)} frames, {motion.sum()} above motion floor {motion_floor:g}")
    print("Best pairing counts (within, top-first cross, bottom-first cross):",
          np.bincount(best[motion], minlength=3))
    if motion.any():
        print("Median weave residuals:", np.round(np.median(scores[motion], axis=0), 2))
    print("Transitions with one parity changing less than half as much:", repeat.sum())
    candidates = []
    qualified = 0
    for start in range(0, len(frame) - 49, 25):
        sl = slice(start, start + 50)
        eligible = motion[sl]
        if eligible.sum() < 25:
            continue
        qualified += 1
        events = labels[sl]
        for pattern in patterns:
            expected = (pattern[sl] != 0) & eligible
            observed = events != 0
            hits = (observed & expected & (events == pattern[sl])).sum()
            if expected.sum() >= 8 and hits >= 0.75 * max(expected.sum(), observed.sum()):
                candidates.append(int(frame[start]))
                break
    print(f"3:2-like windows among {qualified} qualified 50-transition windows:",
          len(candidates), "start frames:", candidates[:30])

    for start in range(0, len(frame), 7500):
        sl = slice(start, start + 7500)
        print(f"Frame range {frame[start]}–{frame[sl][-1]}:",
              np.bincount(best[sl][motion[sl]], minlength=3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", nargs="+")
    parser.add_argument("--motion-floor", type=float, default=2)
    args = parser.parse_args()
    for path in args.trace:
        summarize(path, args.motion_floor)
