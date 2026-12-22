"""Read-only MCP tools for one Episode Finder investigation."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from importlib.util import find_spec
import json
from io import StringIO
from math import floor, isfinite
from pathlib import Path
import re
import sys
from uuid import uuid4

from mcp.server.fastmcp import FastMCP
from epguides import load_epguides


DEMO_EPISODES = [
    {"id": "S01E01", "title": "First Light"},
    {"id": "S01E02", "title": "Second Wind"},
    {"id": "S01E03", "title": "The Last Crossing"},
]

DEFAULT_SLATE_CODE_PATTERN = r"(?=.*[A-Z])(?=.*[0-9IOSZ])[A-Z0-9][A-Z0-9-]{0,9}[0-9IOSZ]{2}"


def slate_code_candidates(observations, pattern=DEFAULT_SLATE_CODE_PATTERN):
    """Collect distinct standalone code-like OCR lines with their frame context."""
    if not pattern or len(pattern) > 256:
        raise ValueError("Provide a nonempty code pattern of at most 256 characters")
    try:
        expression = re.compile(pattern, re.IGNORECASE)
    except re.error as exc:
        raise ValueError(f"Invalid production-code pattern: {exc}") from exc
    candidates = {}
    for observation in observations:
        lines = observation["lines"]
        context = [line["text"] for line in lines]
        context_text = " ".join(context).casefold()
        support = [phrase for phrase in ("copyright", "all rights reserved", "corporation", "production")
                   if phrase in context_text]
        for line in lines:
            raw = line["text"].strip()
            code = raw.strip("()[]{}\"'.,:; ")
            if not expression.fullmatch(code):
                continue
            key = code.upper()
            seconds = observation["seconds"]
            candidate = candidates.setdefault(key, {"code": code, "source_seconds": [], "confidence": -1})
            if seconds not in candidate["source_seconds"]:
                candidate["source_seconds"].append(seconds)
            if line["confidence"] > candidate["confidence"]:
                candidate.update(raw_text=raw, seconds=seconds, confidence=line["confidence"], box=line["box"],
                                 supporting_phrases=support, nearby_text=[text for text in context if text != raw],
                                 evidence_file=observation.get("evidence_file"))
    return sorted(candidates.values(), key=lambda candidate: (
        -any(char.isdigit() for char in candidate["code"]), -len(candidate["supporting_phrases"]),
        -len(candidate["source_seconds"]), -sum(char.isdigit() for char in candidate["code"]), -candidate["confidence"]))


def make_server(video=None, guide=None, extractor=None, device="cpu", demo=False, season=None, refresh_guide=False,
                evidence_dir=None, reference=None, closing_reference=None):
    if not demo:
        # Initialize native video libraries before the MCP stdio event loop starts.
        with redirect_stdout(sys.stderr):
            from episode_title_finder import Region, compare_text_suggestions as score_text, scan_text as read_text
            from search_episode_title import load_engines, load_hebrew_engines
            from ocr_diagnostics import bright_single_line_crop, bright_text_line_focus_crop
            from locate_breaks import find_reference_matches
            from video_sampling import sample_video
            from video_probes import scan_transitions, track_glyphs, composite_glyphs_with_samples
            import cv2
            import av
    server = FastMCP("Episode Finder")
    remote_guide = not demo and "://" in str(guide)
    guide_result = None
    if demo:
        guide_result = {"source": "simulated guide", "episodes": DEMO_EPISODES}
    elif not remote_guide:
        episodes = json.loads(Path(guide).read_text(encoding="utf-8-sig"))
        if season is not None:
            episodes = [episode for episode in episodes if episode["id"].startswith(f"S{season:02d}E")]
            if not episodes:
                raise ValueError(f"No season {season} episodes in {guide}")
        guide_result = {"source": str(guide), "episodes": episodes}
    engines = {}
    single_line_engine = None
    remaining_frames = 960
    remaining_ocr_calls = 240
    observed_text = set()

    def video_duration():
        if demo:
            return 120.0
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            duration = (float(stream.duration * stream.time_base) if stream.duration is not None
                        else float(container.duration / av.time_base) if container.duration is not None else None)
        if duration is None or not isfinite(duration) or duration <= 0:
            raise ValueError("Video duration is unavailable")
        return duration

    @server.tool()
    def get_episode_list() -> dict:
        """Return the episode IDs, titles and any aliases from the supplied guide."""
        nonlocal guide_result
        if guide_result is None:
            guide_result = load_epguides(str(guide), season, refresh=refresh_guide)
        return guide_result

    if not demo:
        @server.tool()
        def compare_text_suggestions(suggestions: list[str], observations: dict[str, list[str]],
                                     max_results: int = 5, rank_by: str = "similarity") -> dict:
            """Compare proposed text (including translations) with actual OCR variants.

            Pass several plausible translations of one guide title, and a mapping
            of observation IDs to actual OCR strings. Returns the best suggestion
            per observation and the best observation for every suggestion, ranked
            by normalized character similarity (0 to 1), and the differing
            character sequences. edit_distance is the minimum number of single
            character insertions, deletions or substitutions (Levenshtein);
            edit_similarity is 1 minus that distance divided by the longer
            normalized string length. Set rank_by='edit_similarity' to use it
            for ranking, or 'similarity' (default) for SequenceMatcher.
            Punctuation and case are
            normalized. Use scores as supporting evidence: a short string can
            have low similarity after just one OCR mistake, and a high similarity
            can occur by chance. This tool does not translate or identify episodes.
            """
            return {"suggestions": suggestions, **score_text(suggestions, observations, max_results, rank_by)}

        @server.tool()
        def get_video_info() -> dict:
            """Return the actual video duration in seconds and frame dimensions.

            Use duration_seconds as the end of the entire recording, independently
            of any search window. Tail-relative queries calculate offsets from it.
            """
            with av.open(str(video)) as container:
                stream = container.streams.video[0]
                duration = (float(stream.duration * stream.time_base) if stream.duration is not None
                            else float(container.duration / av.time_base) if container.duration is not None else None)
                if duration is None or not isfinite(duration) or duration <= 0:
                    raise ValueError("Video duration is unavailable")
                return {"duration_seconds": duration, "width": stream.width, "height": stream.height}

    def match_landmark(image_path, start, end, interval, mse_threshold, ignore_y_band):
        if (not all(map(isfinite, (start, end, interval, mse_threshold)))
                or not 0 <= start < end or end - start > 600 or interval <= 0 or mse_threshold < 0):
            raise ValueError("Provide an ordered nonnegative search range of at most 600 seconds, positive interval and nonnegative threshold")
        print(f"Landmark scan: {image_path.name}, {start:g}-{end:g}s", file=sys.stderr, flush=True)
        with redirect_stdout(sys.stderr), redirect_stderr(StringIO()):
            hits = find_reference_matches(video, [image_path], skip_ahead_s=2, match_window_s=1,
                                          mse_threshold=mse_threshold, sample_interval_s=interval,
                                          start_at_s=start, stop_at_s=end, max_matches=5, min_tail_s=None,
                                          ignore_y_band=ignore_y_band)
        matches = []
        for hit in hits:
            entry = {"seconds": hit.timestamp_s, "distance": hit.distance}
            if evidence_dir is not None:
                samples = sample_video(video, max(0, hit.timestamp_s - .002), hit.timestamp_s + .002, 1)
                try:
                    sample = next(samples, None)
                    if sample is not None:
                        evidence_dir.mkdir(parents=True, exist_ok=True)
                        name = f"landmark-{hit.timestamp_s:.3f}-{uuid4().hex[:8]}.png"
                        ok, encoded = cv2.imencode(".png", sample.image)
                        if not ok:
                            raise OSError("Could not encode landmark evidence")
                        with (evidence_dir / name).open("xb") as stream:
                            stream.write(encoded.tobytes())
                        entry["evidence_file"] = f"{evidence_dir.name}/{name}"
                        entry["pts"] = sample.pts
                    else:
                        entry["evidence_error"] = "Could not replay the matched frame"
                except (OSError, cv2.error) as exc:
                    entry["evidence_error"] = str(exc)
                finally:
                    samples.close()
            matches.append(entry)
        print(f"Landmark scan completed: {len(matches)} hits", file=sys.stderr, flush=True)
        return {"reference": image_path.name, "requested_window": [start, end], "interval": interval,
                "mse_threshold": mse_threshold, "ignore_y_band": ignore_y_band, "matches": matches,
                "hit_limit_reached": len(matches) == 5}

    if reference is not None and not demo:
        reference = Path(reference)
        if not reference.is_file():
            raise ValueError(f"Reference image unavailable: {reference}")

        @server.tool()
        def find_landmark(start: float, end: float, interval: float = .5, mse_threshold: float = 600,
                          ignore_y_band: tuple[float, float] | None = None) -> dict:
            """Find video frames resembling the reference image supplied at startup.

            Times are stream-relative seconds. Search at most 600 seconds per
            call. Uses locate_breaks' center-cropped, luminance-normalized,
            shift-tolerant MSE comparison. Lower distance is a better match.
            An optional ignore_y_band [top,bottom] excludes normalized rows
            from both images. This does not spend the text-scan or OCR budgets.
            """
            return match_landmark(reference, start, end, interval, mse_threshold, ignore_y_band)

    if closing_reference is not None and not demo:
        closing_reference = Path(closing_reference)
        if not closing_reference.is_file():
            raise ValueError(f"Closing reference image unavailable: {closing_reference}")

        @server.tool()
        def find_closing_landmark(tail_seconds: float = 30, interval: float = .25, mse_threshold: float = 600,
                                  ignore_y_band: tuple[float, float] | None = None) -> dict:
            """Search the final tail_seconds of the video for the supplied closing reference.

            Optional ignore_y_band [top,bottom] ignores changing horizontal rows
            (normalized full-frame y coordinates, e.g. [0.3333,0.6667]). The
            original matched frame is preserved for subsequent OCR. Returns
            absolute stream-relative timestamps; no OCR budget is used.
            """
            if not isfinite(tail_seconds) or not 0 < tail_seconds <= 600:
                raise ValueError("tail_seconds must be in (0, 600]")
            duration = video_duration()
            result = match_landmark(closing_reference, max(0, duration - tail_seconds), duration,
                                    interval, mse_threshold, ignore_y_band)
            result["video_duration_seconds"] = duration
            return result

    if not demo:
        @server.tool()
        def scan_persistent_text(start: float, end: float, region: tuple[float, float, float, float],
                                 language: str, interval: float = .2, min_frames: int = 3,
                                 max_tracks: int = 5) -> dict:
            """Find persistent bright text-like strokes in a bounded window and OCR each complete track.

            Useful for a short white title over moving video. Track stable strokes
            across frames, composite each track, focus the strongest horizontal line,
            then recognize both bright-on-dark and dark-on-bright polarity variants.
            Returns the actual contributing sample times, boxes, OCR strings and saved
            crops. A composite is one observation, not independent raw-frame evidence.
            The region must be normalized; the search lasts at most 30 seconds.
            """
            nonlocal remaining_frames, remaining_ocr_calls, single_line_engine
            x0, y0, x1, y1 = region
            if not (all(map(isfinite, (start, end, interval))) and 0 <= start < end and end-start <= 30 and
                    interval >= .1 and 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1 and
                    language in ("he", "en") and 2 <= min_frames <= 120 and 1 <= max_tracks <= 10):
                raise ValueError("Invalid persistent-text window, region, language or track settings")
            tracks = sorted(track_glyphs(video, (start, end), patch=region, interval=interval, min_frames=min_frames),
                            key=lambda track: (-track.frame_count, track.start))[:max_tracks]
            observations, evidence = [], []
            frames = calls = 0
            if tracks and language not in engines:
                with redirect_stdout(sys.stderr):
                    if language == "he":
                        engines["he"], single_line_engine = load_hebrew_engines(extractor, device)
                    else:
                        engines.update(load_engines(extractor, {language}, device))
            engine = single_line_engine if language == "he" else engines.get(language)

            def save(image, label, seconds):
                if evidence_dir is None:
                    return None
                evidence_dir.mkdir(parents=True, exist_ok=True)
                name = f"persistent-{seconds:.3f}-{label}-{uuid4().hex[:8]}.png"
                ok, encoded = cv2.imencode(".png", image)
                if not ok:
                    return None
                with (evidence_dir / name).open("xb") as stream:
                    stream.write(encoded.tobytes())
                return f"{evidence_dir.name}/{name}"

            for track in tracks:
                if remaining_frames - frames < 2 or remaining_ocr_calls - calls < 1:
                    break
                try:
                    composite, samples = composite_glyphs_with_samples(video, (track.start, track.end), patch=region,
                        interval=interval, max_frames=min(120, remaining_frames-frames))
                except ValueError:
                    continue
                frames += len(samples)
                seconds, pts, (height, width) = samples[len(samples)//2]
                source_seconds = [sample[0] for sample in samples]
                composite_file = save(composite, "composite", seconds)
                prepared = bright_text_line_focus_crop(255-composite)
                if prepared is None:
                    continue
                crop, (left, top, _, _) = prepared
                for polarity, image in (("bright", crop), ("dark", 255-crop)):
                    if remaining_ocr_calls - calls < 1:
                        break
                    calls += 1
                    filename = save(image, polarity, seconds)
                    entry = {"file": filename, "seconds": seconds, "method": "temporal", "composite_file": composite_file}
                    if filename:
                        evidence.append(entry)
                    with redirect_stdout(sys.stderr):
                        lines = list(engine(image))
                    if lines:
                        dx, dy = floor(x0*width)+left, floor(y0*height)+top
                        observations.append({"seconds": seconds, "pts": pts, "language": language,
                            "source_seconds": source_seconds, "method": "temporal", "polarity": polarity,
                            "evidence_file": filename, "lines": [{"text": line.text, "confidence": line.confidence,
                            "box": [line.box[0]+dx, line.box[1]+dy, line.box[2]+dx, line.box[3]+dy]} for line in lines]})
            remaining_frames -= frames
            remaining_ocr_calls -= calls
            observed_text.update(line["text"].upper() for obs in observations for line in obs["lines"])
            return {"requested_window": [start, end], "scanned_window": [start, end], "region": region,
                    "language": language, "interval": interval, "temporal": True, "single_line": language == "he",
                    "tracks": [asdict(track) for track in tracks], "observations": observations, "evidence": evidence,
                    "sampled_frames": frames, "ocr_calls": calls, "remaining_frames": remaining_frames,
                    "remaining_ocr_calls": remaining_ocr_calls, "simulated": False}

        @server.tool()
        def find_transitions(start: float, end: float, kind: str = "any",
                             region: tuple[float, float, float, float] = (0, 0, 1, 1),
                             interval: float = .08, near_black: bool = False,
                             dark_luma: float = 10, min_duration: float = .4,
                             min_luma_change: float = 12, max_results: int = 50, adaptive: bool = True) -> dict:
            """Find candidate fade-outs, fade-ins and sustained dark intervals within absolute seconds.

            For a fade-out to almost black, use kind='fade_out', near_black=true;
            dark_luma is the maximum final mean brightness (0–255). A fade-in to/from
            darkness uses the initial brightness. Ordinary brightness ramps can also
            resemble fades: compare the returned start/end luminance and timing.
            Search up to 600 seconds per call. Region is a normalized rectangle;
            measure fade brightness over the main picture or whole frame, independently
            of the region in which text is expected. Longer sustained ramps are returned first.
            The result includes actual transition times and nearby dark/fade-in events
            after a fade-out, plus a recommended OCR window covering five seconds
            before the fade-out through five seconds after the related fade-in.
            Titles may appear before, during or after either fade. If near_black
            is requested and no qualifying event is found, adaptive=true retries
            with finer sampling (0.04 s), shorter ramps (0.12 s) and a relaxed
            darkness threshold (25). Set adaptive=false for exactly the supplied
            thresholds. The result reports the thresholds actually used. No OCR
            budget is consumed.
            """
            x0, y0, x1, y1 = region
            if not (all(map(isfinite, (start, end, interval, dark_luma, min_duration, min_luma_change))) and
                    0 <= start < end and end - start <= 600 and interval >= .04 and
                    0 <= dark_luma <= 255 and min_duration > 0 and min_luma_change > 0 and
                    0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1 and 1 <= max_results <= 200 and
                    kind in ("any", "fade_out", "fade_in", "dark_interval")):
                raise ValueError("Specify a valid bounded transition search, region, thresholds and event kind")
            def search(sample_interval, darkness, duration):
                events = scan_transitions(video, (start, end), patch=region, interval=sample_interval,
                                          dark_luma=darkness, min_duration=duration,
                                          min_luma_change=min_luma_change)
                selected = [event for event in events if (kind == "any" or event.kind == kind) and
                            (not near_black or event.kind == "dark_interval" or
                             (event.end_luma if event.kind == "fade_out" else event.start_luma) <= darkness)]
                return events, selected

            events, selected = search(interval, dark_luma, min_duration)
            search_passes = [{"interval": interval, "dark_luma": dark_luma, "min_duration": min_duration,
                              "total_matches": len(selected)}]
            if adaptive and near_black and not selected:
                relaxed = (min(interval, .04), max(dark_luma, 25), min(min_duration, .12))
                if relaxed != (interval, dark_luma, min_duration):
                    interval, dark_luma, min_duration = relaxed
                    events, selected = search(*relaxed)
                    search_passes.append({"interval": interval, "dark_luma": dark_luma, "min_duration": min_duration,
                                          "total_matches": len(selected)})
            selected.sort(key=lambda event: (-(event.end - event.start), event.start))
            observations = []
            for event in selected[:max_results]:
                result = asdict(event)
                if event.kind == "fade_out":
                    result["following_dark_intervals"] = [asdict(other) for other in events
                        if other.kind == "dark_interval" and other.start <= event.end + 1 and other.end >= event.end - .5]
                    result["following_fade_ins"] = [asdict(other) for other in events
                        if other.kind == "fade_in" and event.end - .1 <= other.start <= event.end + 5 and
                        (not near_black or other.start_luma <= dark_luma)]
                related_end = max([event.end] + [other["end"] for other in result.get("following_dark_intervals", [])]
                                  + [other["end"] for other in result.get("following_fade_ins", [])])
                result["title_search_window"] = [max(0, event.start - 5), related_end + 5]
                observations.append(result)
            return {"requested_window": [start, end], "kind": kind, "region": region, "interval": interval,
                    "near_black": near_black, "dark_luma": dark_luma, "events": observations,
                    "total_matches": len(selected), "hit_limit_reached": len(selected) > max_results,
                    "search_passes": search_passes}

        @server.tool()
        def production_code_candidates(code: str, tolerance: int = 2, allow_ocr_substitutions: bool = False,
                                       season_override: int | None = None) -> dict:
            """Suggest episode IDs for a production code under a user-supplied numbering convention.

            Use when the operator says final two digits mean an approximate episode
            number. If initial digits encode the season (e.g. 4ADH14), omit
            season_override. If the prefix is unrelated to season (e.g. 5V05),
            pass the operator's explicit season as season_override.
            Return guide entries within tolerance episodes, not a definitive ID.
            Set allow_ocr_substitutions=true when the last two characters must be
            digits and OCR may confuse I/1, O/0, S/5 or Z/2. The raw code is retained.
            """
            normalized = code.strip().upper()
            if video is not None and not any(re.search(r"(?<![A-Z0-9])" + re.escape(normalized) + r"(?![A-Z0-9])", text)
                                             for text in observed_text):
                raise ValueError("This production code has not been observed by OCR in the current video. Search the actual text first; an example in the instructions is not evidence.")
            prefix = r"\d+[A-Z][A-Z0-9]*" if season_override is None else r"[A-Z0-9]*[A-Z][A-Z0-9]*"
            if allow_ocr_substitutions and re.fullmatch(prefix + r"[0-9IOSZ]{2}", normalized):
                normalized = normalized[:-2] + normalized[-2:].translate(str.maketrans("IOSZ", "1052"))
            match = re.fullmatch(r"(\d+)[A-Z][A-Z0-9]*(\d{2})" if season_override is None else prefix + r"(\d{2})", normalized)
            if not match or not 0 <= tolerance <= 10 or (season_override is not None and season_override <= 0):
                raise ValueError("Expected digits, letters, two final digits and tolerance between 0 and 10")
            if season_override is None:
                nominal_season, nominal_episode = map(int, match.groups())
            else:
                nominal_season, nominal_episode = season_override, int(match.group(1))
            guide = get_episode_list()
            candidates = []
            for episode in guide["episodes"]:
                number = re.fullmatch(r"S(\d+)E(\d+)", episode["id"], re.IGNORECASE)
                if number is None:
                    continue
                s, e = map(int, number.groups())
                if s == nominal_season and abs(e - nominal_episode) <= tolerance:
                    candidates.append(episode)
            return {"code": code, "normalized_code": normalized, "nominal_season": nominal_season, "nominal_episode": nominal_episode,
                    "tolerance": tolerance, "candidates": candidates, "approximate": True}

    def scan_text_impl(start: float, region: tuple[float, float, float, float], language: str,
                  end: float | None = None, duration_seconds: float | None = None,
                  interval: float = .5, dark_background_only: bool = False, single_line: bool = False,
                  temporal: bool = True, focus_line: bool = False, on_observation=None) -> dict:
        """Read text in the current video. Start and end are absolute seconds from the video start.

        Specify either end (absolute timestamp) OR duration_seconds (length of
        the scan after start). For example, start=335 and duration_seconds=60
        searches from 335 to 395 seconds. Do not pass both.

        Region is normalized [left, top, right, bottom], each between 0 and 1.
        Language is 'en' or 'he'. Default interval is 0.5 seconds; use 0.25 for
        close inspection. A scan can sample up to 240 frames or 120 seconds.
        The investigation has separate budgets of 960 sampled frames and 240
        OCR calls. Return raw OCR and actual times.
        Set dark_background_only for white titles on black: only run OCR when
        at least 90% of the full frame is near black (luma <= 45).
        Set single_line for a single bright Hebrew title on black. This tightly
        crops bright pixels and directly recognizes the whole line without text detection.
        focus_line (default false) isolates the strongest horizontal band of
        bright pixels before recognition. Requires single_line=true (Hebrew).
        Try it for a short white title expected to occupy one line, especially
        when ordinary OCR is garbled or incomplete on a complex background or
        unrelated bright objects interfere with the crop. Avoid it for multiple
        lines or unknown text layouts: it can discard useful text. If the focused
        result is inconclusive, compare with OCR using focus_line=false.
        Temporal filtering is on by default: nearby samples within 0.75 seconds
        form a persistent-glyph composite. Sparse samples or an unreadable
        composite fall back to ordinary frame OCR. Set temporal=false for raw frames.
        Composite source_seconds identify the contributing frames; overlapping
        composites are not independent confirmations.
        """
        nonlocal remaining_frames, remaining_ocr_calls, single_line_engine
        if (end is None) == (duration_seconds is None):
            raise ValueError("Specify exactly one of end (absolute seconds) or duration_seconds (length after start)")
        if duration_seconds is not None:
            end = start + duration_seconds
        if not all(map(isfinite, (start, end, interval, *region))) or not 0 <= start <= end or interval <= 0:
            raise ValueError("Expected finite, ordered absolute times and a positive interval. For a relative search length, pass duration_seconds instead of end.")
        x0, y0, x1, y1 = region
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1) or language not in ("en", "he"):
            raise ValueError("Expected a nonempty normalized region and language en or he")
        if single_line and language != "he":
            raise ValueError("Single-line recognition is currently available for Hebrew")
        if focus_line and not single_line:
            raise ValueError("focus_line requires single_line recognition")
        if remaining_frames <= 0:
            raise ValueError("Investigation frame budget exhausted")
        if remaining_ocr_calls <= 0:
            raise ValueError("Investigation OCR budget exhausted")
        limit = min(240, remaining_frames)
        last_sample = None

        def record_sample(sample):
            nonlocal last_sample
            last_sample = sample.seconds
        evidence = []
        evidence_errors = []
        scan_id = uuid4().hex[:8]

        def save_input(sample, area, method, source_seconds, image, crop):
            index = len(evidence) + len(evidence_errors) + 1
            stem = f"{scan_id}-{index:03d}-{sample.seconds:.3f}-{area.language}-{method}"
            try:
                evidence_dir.mkdir(parents=True, exist_ok=True)

                def save_png(name, pixels):
                    ok, encoded = cv2.imencode(".png", pixels)
                    if not ok:
                        raise OSError("Could not encode OCR evidence")
                    path = evidence_dir / name
                    with path.open("xb") as stream:
                        stream.write(encoded.tobytes())
                    return f"{evidence_dir.name}/{name}"

                path = save_png(f"{stem}-ocr.png", crop)
                entry = {"file": path, "seconds": sample.seconds, "pts": sample.pts, "region": area.bounds,
                         "method": method, "source_seconds": source_seconds}
                evidence.append(entry)
                if method == "temporal" and single_line:
                    try:
                        entry["composite_file"] = save_png(f"{stem}-composite.png", image)
                    except (OSError, cv2.error) as exc:
                        evidence_errors.append(str(exc))
                return path
            except (OSError, cv2.error) as exc:
                evidence_errors.append(str(exc))
                return None
        # Restrict the requested scan to a bounded range, reporting the effective end.
        effective_end = min(end, start + 120, start + (limit - 1) * interval)
        stopped_early = False
        if demo:
            # Simulated OCR: the title appears only between 90 and 93 seconds.
            frame_limit = min(limit, remaining_ocr_calls, floor((effective_end - start) / interval + 1e-9) + 1)
            observations = []
            frames = calls = 0
            for i in range(frame_limit):
                if calls >= remaining_ocr_calls:
                    break
                seconds = start + i * interval
                frames += 1
                calls += 1
                last_sample = seconds
                if 90 <= seconds < 93 and language == "en" and y0 <= .4 and y1 >= .6 and x0 <= .2 and x1 >= .8:
                    observation = {"seconds": seconds, "pts": round(seconds * 1000), "language": "en",
                                   "lines": [{"text": "SECOND WIND", "box": [128, 144, 512, 216], "confidence": .96}]}
                    observations.append(observation)
                    def read_same_frame(extra_region):
                        nonlocal calls
                        if calls >= remaining_ocr_calls:
                            return None
                        calls += 1
                        return observation if extra_region[0] <= .2 and extra_region[1] <= .4 and extra_region[2] >= .8 and extra_region[3] >= .6 else None
                    if on_observation is not None and on_observation(observation, read_same_frame):
                        stopped_early = True
                        break
        else:
            # OCR libraries can emit startup messages. Keep MCP stdout for protocol traffic.
            with redirect_stdout(sys.stderr):
                print(f"OCR scan: {language}, {start:g}–{effective_end:g}s, interval {interval:g}s", flush=True)
                if language not in engines:
                    print(f"Loading {language} OCR engine ({device})", flush=True)
                    if language == "he":
                        engines["he"], single_line_engine = load_hebrew_engines(extractor, device)
                    else:
                        engines.update(load_engines(extractor, {language}, device))
                    print(f"Loaded {language} OCR engine", flush=True)
                selected = {language: single_line_engine if single_line else engines[language]}
                def handle_observation(observation, read_same_frame):
                    nonlocal stopped_early
                    def read_extra(bounds):
                        extra = read_same_frame(Region(language, bounds))
                        return asdict(extra) if extra is not None else None
                    stopped_early = bool(on_observation(asdict(observation), read_extra))
                    return stopped_early
                found, frames, calls = read_text(video, (start, effective_end), [Region(language, region)],
                                                 selected, interval=interval, max_frames=limit,
                                                 dark_background_only=dark_background_only, temporal=temporal,
                                                 prepare=(bright_text_line_focus_crop if focus_line else bright_single_line_crop) if single_line else None,
                                                 evidence_sink=save_input if evidence_dir is not None else None,
                                                 max_ocr_calls=remaining_ocr_calls, on_sample=record_sample,
                                                 on_observation=handle_observation if on_observation is not None else None)
                print(f"OCR completed: {frames} sampled frames, {calls} OCR calls", flush=True)
            observations = [asdict(item) for item in found]
        remaining_frames -= frames
        remaining_ocr_calls -= calls
        observed_text.update(line["text"].upper() for observation in observations for line in observation["lines"])
        if (remaining_ocr_calls == 0 or stopped_early) and last_sample is not None:
            effective_end = min(effective_end, last_sample)
        return {"requested_window": [start, end], "scanned_window": [start, effective_end],
                "region": region, "language": language, "interval": interval,
                "dark_background_only": dark_background_only,
                "single_line": single_line, "focus_line": focus_line,
                "temporal": temporal, "evidence": evidence, "evidence_errors": evidence_errors,
                "sampled_frames": frames, "ocr_calls": calls, "remaining_frames": remaining_frames,
                "remaining_ocr_calls": remaining_ocr_calls,
                "observations": observations, "simulated": demo, "stopped_early": stopped_early}

    def scan_text(start: float, region: tuple[float, float, float, float], language: str,
                  end: float | None = None, duration_seconds: float | None = None,
                  interval: float = .5, dark_background_only: bool = False, single_line: bool = False,
                  temporal: bool = True, focus_line: bool = False) -> dict:
        return scan_text_impl(start, region, language, end, duration_seconds, interval,
                              dark_background_only, single_line, temporal, focus_line)

    scan_text.__doc__ = scan_text_impl.__doc__
    server.tool()(scan_text)

    if not demo:
        @server.tool()
        def scan_production_slate(tail_seconds: float = 20,
                                  region: tuple[float, float, float, float] = (0, 0, 1, 1),
                                  interval: float = .5, dark_background_only: bool = True,
                                  code_pattern: str = DEFAULT_SLATE_CODE_PATTERN) -> dict:
            """Read English text in the closing production slate, without assuming a code format.

            This tool always uses English multiline OCR on actual frames in the
            final tail_seconds of the entire video. It is independent of the
            language of the episode title. Use it first when the production-code
            format is unknown. A broad configurable regular expression identifies
            standalone alphanumeric OCR lines with digit-like suffixes. Candidates
            are ranked by actual digits, nearby copyright/production phrases,
            repeated frames and OCR confidence. Inspect the observed text to infer
            the format. If no candidate matches, try a different code_pattern or
            inspect the raw observations. The initial pass
            selects predominantly dark frames; retry with dark_background_only
            false if it misses. Use a narrower region or interval for refinement.
            """
            if not isfinite(tail_seconds) or not 0 < tail_seconds <= 120:
                raise ValueError("tail_seconds must be in (0, 120]")
            duration = video_duration()
            result = scan_text_impl(max(0, duration - tail_seconds), region, "en", end=duration,
                                    interval=interval, dark_background_only=dark_background_only, temporal=False)
            return {**result, "tail_seconds": tail_seconds, "code_pattern": code_pattern,
                    "code_candidates": slate_code_candidates(result["observations"], code_pattern)}

    @server.tool()
    def find_text_pattern(pattern: str, region: tuple[float, float, float, float], language: str,
                          start: float | None = None, end: float | None = None, tail_seconds: float | None = None,
                          interval: float = .25, supporting_text: list[str] | None = None,
                          support_region: tuple[float, float, float, float] = (0, 0, 1, 1),
                          minimum_support: int | None = None, minimum_confirmations: int = 1,
                          min_confidence: float = .5, dark_background_only: bool = False) -> dict:
        """Find text matching a case-insensitive regular expression in a specified video region.

        Specify start/end absolute seconds OR tail_seconds relative to the video end.
        The primary region is scanned on raw frames at interval seconds. On a pattern
        hit, supporting_text phrases are checked using OCR of support_region on that
        same frame, in the same language, without scanning that region on other frames.
        Supporting phrases use case-insensitive literal matching; minimum_support defaults
        to one if phrases are supplied and zero otherwise. Require minimum_confirmations
        distinct frames with the same matched text and sufficient supporting phrases.
        Stop early when this requirement is met. Returns raw OCR, actual timestamps,
        supporting observations, unconfirmed hits and shared frame/OCR budget usage.
        No production-code convention or particular show is assumed.
        Set dark_background_only=true for a first pass restricted to predominantly black frames.
        """
        if tail_seconds is not None:
            if start is not None or end is not None or not isfinite(tail_seconds) or not 0 < tail_seconds <= 120:
                raise ValueError("Specify tail_seconds in (0, 120] without start/end")
            duration = video_duration()
            start, end = max(0, duration - tail_seconds), duration
        elif start is None or end is None:
            raise ValueError("Specify start and end, or tail_seconds")
        if not pattern or len(pattern) > 256:
            raise ValueError("Provide a nonempty regular expression of at most 256 characters")
        try:
            expression = re.compile(pattern, re.IGNORECASE)
        except re.error as exc:
            raise ValueError(f"Invalid regular expression: {exc}") from exc
        def folded(text):
            return " ".join(text.casefold().split())

        phrases = list({folded(phrase): phrase.strip() for phrase in (supporting_text or []) if phrase.strip()}.values())
        required = min(1, len(phrases)) if minimum_support is None else minimum_support
        x0, y0, x1, y1 = support_region
        if not (0 <= required <= len(phrases) and 1 <= minimum_confirmations <= 240 and
                0 <= min_confidence <= 1 and 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError("Invalid confirmation, support, confidence or supporting region settings")
        hits = []
        confirmed = {}
        spelling = {}

        def inspect_observation(observation, read_same_frame):
            matches = [(line, match.group(0)) for line in observation["lines"] if line["confidence"] >= min_confidence
                       for match in expression.finditer(line["text"]) if match.group(0)]
            if not matches:
                return False
            context = (observation if tuple(support_region) == tuple(region) else read_same_frame(support_region)) if phrases else None
            context_text = " ".join(line["text"] for line in (context or {}).get("lines", []))
            support = [phrase for phrase in phrases if folded(phrase) in folded(context_text)]
            for line, matched in matches:
                hit = {"match": matched, "raw_text": line["text"], "seconds": observation["seconds"],
                       "pts": observation["pts"], "confidence": line["confidence"], "box": line["box"],
                       "evidence_file": observation.get("evidence_file"), "supporting_phrases": support,
                       "supporting_observation": context, "support_satisfied": len(support) >= required}
                hits.append(hit)
                if hit["support_satisfied"]:
                    key = folded(matched)
                    spelling.setdefault(key, matched)
                    confirmed.setdefault(key, set()).add(observation["pts"])
            return any(len(frames) >= minimum_confirmations for frames in confirmed.values())

        result = scan_text_impl(start, region, language, end=end, interval=interval, temporal=False,
                                dark_background_only=dark_background_only,
                                on_observation=inspect_observation)
        result.update(pattern=pattern, tail_seconds=tail_seconds, supporting_text=phrases, minimum_support=required,
                      minimum_confirmations=minimum_confirmations, matches=hits,
                      confirmed_matches=[{"text": spelling[text], "distinct_frames": len(frames)} for text, frames in confirmed.items()
                                         if len(frames) >= minimum_confirmations],
                      found=any(len(frames) >= minimum_confirmations for frames in confirmed.values()))
        return result

    if not demo or reference is not None or closing_reference is not None:
        @server.tool()
        def scan_around(center: float, before_seconds: float, after_seconds: float,
                        region: tuple[float, float, float, float], language: str, interval: float = .5,
                        dark_background_only: bool = False, single_line: bool = False,
                        temporal: bool = True, focus_line: bool = False) -> dict:
            """Scan text around an observed timestamp, including frames before and after it.

            All times are seconds. For a title within ±20 seconds of a landmark,
            pass the landmark's exact seconds as center and 20 for each offset.
            MCP calculates the absolute time window. Use the same region, OCR and
            sampling options as scan_text. Both tools share the investigation budgets.
            For an expected single-line white Hebrew title, try single_line=true
            and focus_line=true if background objects cause garbled or incomplete
            OCR. This isolates the strongest horizontal bright-pixel band. Leave
            focus_line=false for multiple lines or unknown layouts, and compare
            with unfocused OCR if the focused result is inconclusive.
            """
            if not all(isfinite(value) and value >= 0 for value in (center, before_seconds, after_seconds)):
                raise ValueError("Expected a nonnegative center and before/after offsets in seconds")
            return scan_text(max(0, center - before_seconds), region, language, end=center + after_seconds,
                             interval=interval, dark_background_only=dark_background_only,
                             single_line=single_line, temporal=temporal, focus_line=focus_line)

    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--guide", help="Local JSON file or epguides show URL")
    parser.add_argument("--season", type=int)
    parser.add_argument("--refresh-guide", action="store_true")
    parser.add_argument("--extractor", type=Path)
    parser.add_argument("--device", choices=("cpu", "gpu:0"), default="cpu")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--evidence-dir", type=Path, help="Save actual OCR inputs to this directory")
    parser.add_argument("--reference", type=Path, help="Optional reference frame for landmark matching")
    parser.add_argument("--closing-reference", type=Path, help="Optional reference frame for tail landmark matching")
    args = parser.parse_args()
    if not args.demo and not all((args.video, args.guide, args.extractor)):
        parser.error("provide --video, --guide and --extractor, or --demo")
    if not args.demo and find_spec("paddle") is not None:
        # Like NumPy/OpenCV, the Windows Paddle native runtime needs to be
        # initialized before the MCP stdio event loop starts its threads.
        with redirect_stdout(sys.stderr):
            import paddle
    make_server(args.video, args.guide, args.extractor, args.device, args.demo,
                args.season, args.refresh_guide, args.evidence_dir, args.reference,
                args.closing_reference).run(transport="stdio")


if __name__ == "__main__":
    main()
