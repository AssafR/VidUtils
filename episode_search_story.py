"""Turn episode title search JSON into a human-readable evidence report."""

import argparse
import json
from pathlib import Path
import sys


REASONS = {
    "no_catalog_evidence": "OCR found text, but none was similar enough to a catalog title.",
    "no_readable_text": "The scan returned no readable text.",
    "unverified_alias": "The leading candidate was supported only by an inferred alias.",
    "ambiguous_catalog_match": "The leading candidates scored too closely to choose reliably.",
    "insufficient_corroboration": "The leading candidate lacked corroboration across frames or languages.",
}


def timestamp(seconds):
    minutes, milliseconds = divmod(round(seconds * 1000), 60_000)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{milliseconds / 1000:06.3f}"


def episode_label(episode):
    return f"{episode['id']} — {episode['title']}"


def observation_key(observation):
    return json.dumps(observation, sort_keys=True)


def observation_line(observation):
    lines = []
    for line in observation["lines"]:
        box = ", ".join(map(str, line["box"]))
        raw = json.dumps(line["text"], ensure_ascii=False)
        lines.append(f"{raw} (OCR confidence {line['confidence']:.2f}, box [{box}])")
    return f"- {timestamp(observation['seconds'])} [{observation['language']}] " + "; ".join(lines)


def render_story(result, *, candidate_limit=3, other_limit=6):
    """Render a search result without needing access to the video or OCR models."""
    if candidate_limit < 1 or other_limit < 0:
        raise ValueError("Candidate limit must be positive and other OCR limit nonnegative")
    observations = result["observations"]
    candidates = result["candidates"]
    episode = result["episode"]
    if episode:
        outcome = f"The search identified {episode_label(episode)}."
    else:
        reason = result["reason"]
        outcome = f"The search was unresolved. {REASONS.get(reason, f'Reason reported: {reason}.')}"
    paragraphs = [
        outcome,
        f"The scan sampled {result['sampled_frames']} frames and made {result['ocr_calls']} OCR calls. "
        f"It recorded {len(observations)} text observations.",
    ]
    shown_keys = set()
    if candidates:
        entries = ["Ranked catalog candidates (scores are ranking values, not probabilities):"]
        for candidate in candidates[:candidate_limit]:
            support = candidate["support"]
            frames = len({item["pts"] for item in support})
            languages = ", ".join(sorted({item["language"] for item in support})) or "none"
            entries.append(
                f"- {episode_label(candidate['episode'])}, score {candidate['score']:.3f}, "
                f"{frames} supporting frame(s), language(s) {languages}."
            )
        hidden = len(candidates) - candidate_limit
        if hidden > 0:
            entries.append(f"({hidden} additional ranked candidate(s) omitted.)")
        paragraphs.append("\n".join(entries))

        # Show one strongest observation per displayed candidate, in time order.
        evidence = []
        for candidate in candidates[:candidate_limit]:
            strongest = candidate["strongest"]
            key = observation_key(strongest)
            if key not in shown_keys:
                shown_keys.add(key)
                evidence.append(strongest)
        evidence.sort(key=lambda item: (item["seconds"], item["language"]))
        paragraphs.append("\n".join([
            "Strongest OCR observations for the displayed candidates "
            "(boxes use source-frame pixels in x0, y0, x1, y1 order):",
            *(observation_line(item) for item in evidence),
        ]))
    other = [item for item in observations if observation_key(item) not in shown_keys]
    if other:
        # Nearby observations can show a second language on the same frame.
        if candidates:
            anchor = candidates[0]["strongest"]["seconds"]
            other.sort(key=lambda item: (abs(item["seconds"] - anchor), item["seconds"]))
        else:
            other.sort(key=lambda item: item["seconds"])
        examples = sorted(other[:other_limit], key=lambda item: item["seconds"])
        lines = ["Other OCR observations:", *(observation_line(item) for item in examples)]
        if len(other) > len(examples):
            lines.append(f"({len(other) - len(examples)} observations omitted; see the JSON for all OCR.)")
        paragraphs.append("\n".join(lines))
    return "\n\n".join(paragraphs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_file", nargs="?", type=Path, help="Search result JSON; defaults to stdin")
    parser.add_argument("--candidates", type=int, default=3)
    parser.add_argument("--other-observations", type=int, default=6)
    args = parser.parse_args(argv)
    try:
        raw = args.json_file.read_text(encoding="utf-8-sig") if args.json_file else sys.stdin.read()
        report = render_story(json.loads(raw.lstrip("\ufeff")), candidate_limit=args.candidates,
                              other_limit=args.other_observations)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Could not render search result: {exc}")
    print(report)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
