"""Recommend interlacing treatment from consecutive-frame cadence traces."""

import argparse
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

LOW_MOTION = "too little motion"


@dataclass(frozen=True)
class InterlacingRecommendation:
    action: str
    window_counts: dict[str, int]
    kind: str = "review"
    inconclusive_reasons: dict[str, int] = field(default_factory=dict)

    def inconclusive_detail(self) -> str:
        return ", ".join(f"{count} {reason}" for reason, count in self.inconclusive_reasons.items())

    def __str__(self):
        return f"Interlacing recommendation: {self.action}"


def _repeat_32(frame, motion, even, odd):
    if len(frame) < 50 or motion.sum() < 25:
        return False
    repeat = motion & (np.minimum(even, odd) < .5 * np.maximum(even, odd))
    parity = np.where(even < odd, 1, 2)
    for phase in range(5):
        index = (frame - phase) % 5
        for first in (1, 2):
            pattern = np.where(index == 0, first, np.where(index == 2, 3 - first, 0))
            expected = (pattern != 0) & motion
            hits = (expected & repeat & (pattern == parity)).sum()
            if expected.sum() >= 8 and hits >= .75 * max(expected.sum(), repeat.sum()):
                return True
    return False


def recommend_interlacing(rows, *, motion_floor=2.0) -> InterlacingRecommendation:
    """Summarize consecutive trace windows without selecting an FFmpeg filter."""
    keys = ("frame", "within", "top_first_cross", "bottom_first_cross", "even_delta", "odd_delta")
    data = np.asarray([[row[key] for key in keys] for row in rows
                       if all(key in row and np.isfinite(row[key]) for key in keys)],
                      dtype=float).reshape(-1, len(keys))
    counts = Counter()
    reasons = Counter()
    # Never treat data on opposite sides of a decode gap as one window.
    segments = np.split(data, np.flatnonzero(np.diff(data[:, 0]) != 1) + 1)
    for segment in segments:
        if not len(segment):
            continue
        for start in range(0, len(segment), 50):
            frame, within, top, bottom, even, odd = segment[start:start + 50].T
            moving = np.maximum(even, odd) >= motion_floor
            if moving.sum() < 12:
                counts["inconclusive"] += 1
                reasons[LOW_MOTION] += 1
                continue
            if _repeat_32(frame.astype(int), moving, even, odd):
                counts["detelecine candidate"] += 1
                continue
            scores = np.stack((within[moving], top[moving], bottom[moving]), axis=1)
            ranked = np.sort(scores, axis=1)
            decisive = ranked[:, 0] < .70 * ranked[:, 1]
            votes = np.bincount(scores.argmin(axis=1)[decisive], minlength=3)
            winner = int(votes.argmax())
            if votes[winner] >= .80 * len(scores):
                counts[("leave as-is", "field match (top-first cross pairing)",
                        "field match (bottom-first cross pairing)")[winner]] += 1
            elif (np.mean(~decisive) >= .80
                  and np.median(within[moving] / np.maximum(even[moving], odd[moving])) >= .45):
                counts["deinterlace candidate"] += 1
            else:
                counts["inconclusive"] += 1
                reasons["motion without a clear pattern"] += 1
    supported = [label for label in counts if label != "inconclusive"]
    if len(supported) > 1:
        action = "mixed evidence; review or process by segment"
    elif not supported:
        action = "inconclusive; review moving shots"
    else:
        action = {
            "leave as-is": "leave as-is (no deinterlacing indicated in analyzed motion)",
            "detelecine candidate": "review for detelecine (3:2-like cadence; synthetic validation only)",
            "deinterlace candidate": "review for deinterlacing (possible field-rate motion)",
        }.get(supported[0], supported[0])
    kind = "review"
    if len(supported) == 1:
        kind = {
            "leave as-is": "progressive",
            "field match (top-first cross pairing)": "fieldmatch_tff",
            "field match (bottom-first cross pairing)": "fieldmatch_bff",
            "deinterlace candidate": "deinterlace_candidate",
            "detelecine candidate": "detelecine_candidate",
        }[supported[0]]
    return InterlacingRecommendation(action, dict(counts), kind, dict(reasons))


def read_trace(path):
    """Yield numerical cadence observations from a probe CSV."""
    import csv

    with open(path, newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            yield {key: float(value) for key, value in row.items() if value}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", nargs="+")
    parser.add_argument("--motion-floor", type=float, default=2)
    args = parser.parse_args()
    for path in args.trace:
        result = recommend_interlacing(read_trace(path), motion_floor=args.motion_floor)
        print(path)
        print(result)
        print("Evidence windows:", result.window_counts)
        if detail := result.inconclusive_detail():
            print(f"Inconclusive breakdown: {detail}.")


if __name__ == "__main__":
    main()
