"""Review a logged two-signal episode investigation using a local Ollama model."""

import argparse
import asyncio
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import sys

from episode_agent import Trace, ollama_chat
from episode_investigation_story import read_events, tool_result, write_story
from episode_mcp import make_server
from episode_title_finder import normalize_title


def text_runs(observations, landmark_seconds, language):
    """Group adjacent similar OCR reads and retain an actual representative read."""
    runs = []
    for obs in sorted(observations, key=lambda observation: observation["seconds"]):
        if obs["language"] != language or not normalize_title(obs["text"]):
            continue
        if language == "he" and not re.search(r"[\u0590-\u05ff]", obs["text"]):
            continue
        run = runs[-1] if runs else None
        if (run and obs["seconds"] - run[-1]["seconds"] <= 1.1 and
                SequenceMatcher(None, normalize_title(run[-1]["text"]), normalize_title(obs["text"]),
                                autojunk=False).ratio() >= .75):
            run.append(obs)
        else:
            runs.append([obs])
    result = []
    for index, run in enumerate(runs, 1):
        best = max(run, key=lambda observation: observation["confidence"])
        variants = list(dict.fromkeys(obs["text"] for obs in sorted(run, key=lambda obs: -obs["confidence"])))
        result.append({"id": f"T{index:02d}", "text": best["text"], "variants": variants[:4],
                       "seconds": best["seconds"], "relative_seconds": round(best["seconds"] - landmark_seconds, 2),
                       "start": run[0]["seconds"], "end": run[-1]["seconds"], "count": len(run),
                       "confidence": best["confidence"]})
    return result


def collect_evidence(events, allow_tail_ocr=False, compare_all_landmarks=False):
    """Read MCP observations only; previous model conclusions are excluded."""
    guide, opening, closing, reference = None, None, None, None
    closing_window = None
    pattern_codes = set()
    observations = []
    pending = None
    for event in events:
        payload = event["payload"]
        if event["event"] == "mcp.start" and "--closing-reference" in payload["args"]:
            reference = payload["args"][payload["args"].index("--closing-reference") + 1]
        if event["event"] == "selected_transition":
            opening = (opening or []) + [payload] if compare_all_landmarks else [payload]
        if event["event"] == "selected_production_code":
            pattern_codes.add(payload["code"].strip().upper())
        if event["event"] == "mcp.request":
            pending = payload.get("name")
        if event["event"] != "mcp.response":
            continue
        result = tool_result(payload)
        if not isinstance(result, dict):
            continue
        if pending == "get_episode_list" and "episodes" in result:
            guide = result["episodes"]
        if pending == "find_landmark" and result.get("matches"):
            opening = result["matches"]
        if pending == "find_closing_landmark":
            if result.get("requested_window"):
                closing_window = result["requested_window"]
            if result.get("matches"):
                closing = result["matches"]
        if pending == "find_text_pattern" and result.get("tail_seconds") is not None:
            closing_window = result.get("requested_window")
            pattern_codes.update(hit["text"].strip().upper() for hit in result.get("confirmed_matches", []))
        if pending == "scan_production_slate":
            closing_window = result.get("requested_window")
        for observation in result.get("observations", []):
            for line in observation["lines"]:
                observations.append({"seconds": observation["seconds"], "text": line["text"],
                                     "confidence": round(line["confidence"], 3), "language": result["language"],
                                     "method": observation.get("method", "frame")})
            if compare_all_landmarks and result["language"] == "he":
                hebrew_lines = [line for line in observation["lines"] if re.search(r"[\u0590-\u05ff]", line["text"])]
                if len(hebrew_lines) > 1:
                    observations.append({"seconds": observation["seconds"],
                        "text": " ".join(line["text"] for line in hebrew_lines),
                        "confidence": min(line["confidence"] for line in hebrew_lines), "language": "he",
                        "method": observation.get("method", "frame")})
        pending = None
    if not (guide and opening and (closing or (allow_tail_ocr and closing_window))):
        raise ValueError("Review requires a guide, opening match and closing match or explicitly enabled tail OCR")
    return guide, opening, closing or [], reference, observations, closing_window, pattern_codes


def choose_evidence(selection, guide, runs, candidates, translation_reviews=()):
    """Resolve the model's selected IDs to actual guide and OCR data."""
    episode = next((entry for entry in guide if entry["id"] == selection["episode_id"]), None)
    title = next((run for run in runs if run["id"] == selection["title_run_id"]), None)
    code = next((entry for entry in candidates if entry.get("code") == selection["raw_code"]), None)
    translation_match = next((match for review in translation_reviews
                              if episode and review["episode"]["id"] == episode["id"]
                              for match in review["matches"]
                              if title and match["observation_id"] == title["id"]), None)
    return {"episode_id": episode["id"] if episode and title else None,
            "title": episode["title"] if episode and title else None,
            "actual_title_text": title["text"] if title else None,
            "title_timestamp": title["seconds"] if title else None,
            "observed_production_code": code["code"] if code else None,
            "normalized_production_code": code["normalized_code"] if code else None,
            "code_neighborhood_supports_title_match": bool(episode and code and
                any(entry["id"] == episode["id"] for entry in code["candidates"])),
            "translation_match": translation_match,
            "explanation": selection["explanation"]}


def validate_review_selection(selection, reviews, raw_codes):
    """Allow a match only when the code and title/episode pair were previously reviewed."""
    if selection.get("episode_id") == "unresolved":
        return selection
    supported = any(review["episode"]["id"] == selection.get("episode_id")
                    and review.get("supported") is True and review.get("title_run_id") == selection.get("title_run_id")
                    for review in reviews)
    if supported and selection.get("raw_code") in raw_codes:
        return selection
    return {**selection, "episode_id": "unresolved", "title_run_id": "unresolved",
            "explanation": "The selected code or title/episode pair did not pass evidence validation. " + selection.get("explanation", "")}


async def suggest_title_translations(chat, trace, title, language):
    """Generate independent candidate translations without any video or OCR evidence."""
    if language == "en":
        return [title]
    language_name = {"he": "Hebrew"}[language]
    suggestions = []
    direct_prompt = (f"Generate several plausible {language_name} translations of one English TV episode title. "
        "Include a literal translation and natural synonyms where possible. For names, give the plain transliteration. "
        "Return only title strings, with no explanations or extra words. Preserve a part number only if present "
        "in the English title. Do not claim to know the actual localized title.")
    direct_schema = {"type": "object", "properties": {"suggestions": {"type": "array",
        "items": {"type": "string"}, "minItems": 1, "maxItems": 6}}, "required": ["suggestions"]}
    try:
        proposed = await chat(trace, direct_prompt, {"guide_title": title}, direct_schema, False)
        suggestions.extend(text.strip() for text in proposed["suggestions"]
                           if isinstance(text, str) and normalize_title(text))
    except (ValueError, TypeError, KeyError):
        pass
    translation_prompt = (f"Translate only the supplied English TV episode title into natural {language_name}. "
        "First give a faithful literal translation. Then give distinct plausible localized alternatives using "
        "synonyms or idiomatic wording. For a proper name, give its usual transliteration. Each field must contain "
        f"only a short title in {language_name}, with no explanation, extra words, duplicated title, or parenthetical "
        "comment. Include a part number only when the English title has one. Leave alternative fields empty if "
        "there is no valid alternative. Do not invent a broadcast title or change the meaning.")
    fields = ("literal", "natural_alternative", "synonym_alternative", "idiomatic_alternative", "name_transliteration")
    translation_schema = {"type": "object", "properties": {field: {"type": "string"} for field in fields},
                          "required": list(fields)}
    try:
        proposed = await chat(trace, translation_prompt, {"guide_title": title}, translation_schema, True)
        suggestions.extend(proposed[field].strip() for field in fields
                           if isinstance(proposed.get(field), str) and normalize_title(proposed[field]))
    except (ValueError, TypeError, KeyError):
        pass
    return list(dict.fromkeys(suggestions))


async def select_title_runs(chat, trace, runs, language_name):
    """Select plausible title OCR separately at each landmark, before seeing the guide."""
    groups = {}
    for run in runs:
        groups.setdefault(run.get("landmark_seconds"), []).append(run)
    selected = []
    for landmark, group in groups.items():
        ids = [run["id"] for run in group]
        schema = {"type": "object", "properties": {"run_ids": {"type": "array", "items": {"enum": ids},
            "maxItems": 3}, "explanation": {"type": "string"}}, "required": ["run_ids", "explanation"]}
        prompt = (f"Inspect actual {language_name} OCR from ONE candidate transition window. Choose up to three OCR run IDs "
                  "that could be the episode title. Look for isolated short title phrases, quotes, and part or episode numbers. "
                  "A series name alone, dialogue and credits are distractors. Multiple lines on the same frame may form a title. "
                  "Return an empty list if no plausible title is visible. Do not identify the episode or translate the text yet.")
        for think in (False, True):
            try:
                answer = await chat(trace, prompt, {"landmark_seconds": landmark, "ocr_runs": group}, schema, think)
                choices = answer["run_ids"]
                if not isinstance(choices, list) or len(choices) > 3 or any(choice not in ids for choice in choices):
                    raise ValueError("Invalid title-run selection")
                selected.extend(run for run in group if run["id"] in choices)
                trace.record("title_run_selection", {"landmark_seconds": landmark, **answer})
                break
            except (ValueError, TypeError, KeyError):
                continue
    return selected


async def translate_observed_title(chat, trace, run, language_name):
    """Translate a selected OCR run without exposing the guide or production code."""
    schema = {"type": "object", "properties": {"english_translation": {"type": "string"},
        "possible_correction": {"type": "string"}, "explanation": {"type": "string"}},
        "required": ["english_translation", "possible_correction", "explanation"]}
    prompt = (f"Translate the supplied actual {language_name} episode-title OCR variants into English. "
              "Preserve meaningful parts and numbers. If a likely spelling error exists, give a possible corrected phrase "
              "and explain the character difference. Leave the proposed correction empty if none is warranted. "
              "Express uncertainty if the text is garbled. Do not identify an episode or invent missing words.")
    for think in (False, True):
        try:
            answer = await chat(trace, prompt, {"ocr_text": run["text"], "ocr_variants": run["variants"]}, schema, think)
            if not all(isinstance(answer.get(key), str) for key in schema["required"]):
                raise ValueError("Invalid title translation")
            return {"observation_id": run["id"], **answer}
        except (ValueError, TypeError, KeyError):
            continue
    return {"observation_id": run["id"], "explanation": "No valid translation returned"}


async def review(args):
    compare_all_landmarks = getattr(args, "compare_all_landmarks", False)
    with args.trace.open(encoding="utf-8") as stream:
        guide, opening, closing, reference, observations, closing_window, pattern_codes = collect_evidence(
            read_events(stream), getattr(args, "allow_tail_ocr", False), compare_all_landmarks)
    args.output.mkdir(parents=True, exist_ok=True)
    log = args.output / "trace.jsonl"
    if log.exists():
        raise FileExistsError(log)
    guide_path = args.output / "guide.json"
    guide_path.write_text(json.dumps(guide, ensure_ascii=False), encoding="utf-8")
    server = make_server(guide=guide_path, closing_reference=reference)
    season_override = getattr(args, "season_override", None)
    code_pattern = r"\d+[A-Z][A-Z0-9]*[0-9IOSZ]{2}" if season_override is None else r"[A-Z0-9]*[A-Z][A-Z0-9]*[0-9IOSZ]{2}"
    raw_codes = sorted(pattern_codes or {obs["text"].strip().upper() for obs in observations
                        if obs["language"] == "en" and re.fullmatch(code_pattern, obs["text"].strip().upper())
                        and (any(abs(obs["seconds"] - match["seconds"]) <= 2 for match in closing) if closing else
                             closing_window[0] <= obs["seconds"] <= closing_window[1])})
    if compare_all_landmarks:
        runs = []
        for landmark in opening:
            start, end = landmark["title_search_window"]
            local = text_runs([obs for obs in observations if start <= obs["seconds"] <= end], landmark["seconds"], args.language)
            ranked = sorted(local, key=lambda run: (-run["count"], -run["confidence"]))[:12]
            for run in sorted(ranked, key=lambda run: run["seconds"]):
                runs.append({**run, "id": f"T{len(runs)+1:02d}", "landmark_seconds": landmark["seconds"]})
    else:
        runs = text_runs(observations, opening[0]["seconds"], args.language)
        focused = [run for run in runs if abs(run["relative_seconds"]) <= args.focus_seconds]
        if focused:
            runs = focused
    if not raw_codes or not runs:
        raise ValueError("No observed title runs or production-code OCR available for candidate review")

    async def chat(trace, prompt, evidence, schema, think):
        request = {"model": args.model, "messages": [{"role": "system", "content": prompt},
                   {"role": "user", "content": json.dumps(evidence, ensure_ascii=False)}], "stream": False,
                   "think": think, "format": schema, "options": {"temperature": 0, "num_ctx": 32768,
                   "num_predict": 4096 if think else 512}}
        trace.record("ollama.request", request)
        response = await asyncio.to_thread(ollama_chat, args.url, request)
        trace.record("ollama.response", response)
        return json.loads(response["message"]["content"])

    tool_calls = 0

    async def call_mcp(trace, name, arguments):
        nonlocal tool_calls
        tool_calls += 1
        trace.record("mcp.request", {"method": "tools/call", "name": name, "arguments": arguments})
        response = await server.call_tool(name, arguments)
        blocks = response[0] if isinstance(response, tuple) else response
        payload = {"content": [block.model_dump(mode="json") for block in blocks]}
        trace.record("mcp.response", payload)
        return tool_result(payload)

    with log.open("x", encoding="utf-8") as stream:
        trace = Trace(stream)
        trace.record("replay.source", {"trace": str(args.trace.resolve())})
        candidates = []
        for raw in raw_codes:
            arguments = {"code": raw, "tolerance": args.tolerance, "allow_ocr_substitutions": True}
            if season_override is not None:
                arguments["season_override"] = season_override
            result = await call_mcp(trace, "production_code_candidates", arguments)
            if isinstance(result, dict) and "candidates" in result:
                candidates.append(result)
        neighborhood = {entry["id"]: entry for code in candidates for entry in code["candidates"]}
        language_name = {"he": "Hebrew", "en": "English"}[args.language]
        observed_translations = []
        if compare_all_landmarks:
            runs = await select_title_runs(chat, trace, runs, language_name)
            for run in runs:
                observed_translations.append(await translate_observed_title(chat, trace, run, language_name))
            if not runs:
                answer = choose_evidence({"episode_id": "unresolved", "title_run_id": "unresolved",
                    "raw_code": raw_codes[0], "explanation": "No plausible title OCR was selected at any investigated landmark."},
                    guide, runs, candidates)
                trace.record("final", {"answer": json.dumps(answer, ensure_ascii=False), "tool_calls": tool_calls})
                write_story(log, args.output / "story.md")
                return answer
        run_ids = [run["id"] for run in runs] + ["unresolved"]
        reviews = []
        translation_reviews = []
        for episode in neighborhood.values():
            suggestions = await suggest_title_translations(chat, trace, episode["title"], args.language)
            comparison = {"episode": episode, "suggestions": suggestions, "matches": []}
            if suggestions:
                scores = await call_mcp(trace, "compare_text_suggestions", {"suggestions": suggestions,
                    "observations": {run["id"]: run["variants"] for run in runs}, "max_results": 10})
                if isinstance(scores, dict):
                    comparison["matches"] = scores.get("matches", [])
            translation_reviews.append(comparison)
            prompt = (f"Compare one English episode title to actual {language_name} OCR phrases. Translate the English title into {language_name}, "
                      "consider synonyms and likely OCR mistakes such as missing duplicated letters. Identify the one OCR phrase "
                      "that is semantically equivalent, or choose unresolved. Do not infer a match from broad themes or assume "
                      "the episode is present. A short phrase may be an idiomatic localized title. The independent translation suggestions "
                      "and MCP character similarities can help: edit_distance counts the minimum character edits and edit_similarity "
                      "normalizes that distance by title length. Examine the exact differences and check whether a plausible OCR substitution "
                      "recovers a meaningful title. A score is not a probability; a short title may have a low score after a single mistake. "
                      "If the suggestions are poor, use semantic comparison. Return JSON with title_run_id "
                      "and a concise explanation of the exact meaningful words.")
            schema = {"type": "object", "properties": {"title_run_id": {"enum": run_ids},
                      "explanation": {"type": "string"}}, "required": ["title_run_id", "explanation"]}
            if compare_all_landmarks:
                prompt += (" A series name alone, generic dialogue, or unrelated credits do not support an episode title. "
                           "Select unresolved if the actual words do not support the full candidate title or a plausible localized translation. "
                           "Set supported=true only for a specific meaningful match, otherwise false.")
                schema["properties"]["supported"] = {"type": "boolean"}
                schema["required"].append("supported")
            try:
                evidence = {"guide_title": episode["title"], "ocr_runs": runs, "translation_comparison": comparison}
                if compare_all_landmarks:
                    evidence["observed_title_translations"] = observed_translations
                decision = await chat(trace, prompt, evidence, schema, False)
                reviews.append({"episode": episode, **decision})
            except (ValueError, TypeError):
                continue
        prompt = f"""# Goal
Identify the episode using the supplied guide, timestamped {language_name} OCR runs, and actual production-code evidence.

## 1. Review collected evidence
- The text runs group adjacent similar OCR reads with actual variants and time relative to the opening landmark. Locate the plausible title near that landmark, often a short isolated or quoted phrase. Actor names and dialogue are distractors.
- Review the observed production code and nearby guide episodes. The code supplies an approximate episode neighborhood.

## 2. Compare titles in both directions
- Review the independent English translations of the selected title runs if provided. Verify their meaning against the actual OCR and guide titles. Localized titles may be playful or idiomatic.
- Review the independently generated translations of each English guide title into {language_name}. Compare them with the actual OCR using the MCP character similarities, edit distances and differences. For plausible OCR errors, identify the observed and proposed characters and explain the resulting meaning.
- Use the individual candidate reviews as additional evidence. Translation suggestions or candidate reviews may be wrong, so verify the supporting words yourself. Consider similarity, meaning, title position and production code together.

## 3. Make the decision
- Choose the actual title run ID and guide episode ID whose evidence supports the match. Choose unresolved if there is no supported lexical or semantic match. A production code alone is insufficient.
- Explain the meaningful words supporting your choice, any OCR errors, and relevant conflicting or distracting evidence. Keep proposed translations separate from observed OCR. Return only the requested JSON fields.

## Case-specific description
{args.instructions}
"""
        eligible_guide = guide
        if compare_all_landmarks:
            eligible_guide = [entry for entry in neighborhood.values() if any(
                review["episode"]["id"] == entry["id"] and review.get("supported") is True
                and review.get("title_run_id") in run_ids[:-1] for review in reviews)]
        schema = {"type": "object", "properties": {"episode_id": {"enum": [entry["id"] for entry in eligible_guide] + ["unresolved"]},
                  "title_run_id": {"enum": run_ids}, "raw_code": {"enum": raw_codes + ["unresolved"]},
                  "explanation": {"type": "string"}}, "required": ["episode_id", "title_run_id", "raw_code", "explanation"]}
        selection = await chat(trace, prompt, {"guide": list(neighborhood.values()) if compare_all_landmarks else guide,
                               "opening_landmark": opening, "closing_landmark": closing,
                               "closing_tail_window": closing_window if not closing else None,
                               f"{language_name.lower()}_text_runs": runs, "production_code_candidates": candidates,
                               "individual_candidate_reviews": reviews,
                               "translation_comparisons": translation_reviews,
                               "observed_title_translations": observed_translations}, schema, True)
        if compare_all_landmarks:
            selection = validate_review_selection(selection, reviews, raw_codes)
        answer = choose_evidence(selection, guide, runs, candidates, translation_reviews)
        trace.record("final", {"answer": json.dumps(answer, ensure_ascii=False), "tool_calls": tool_calls})
    write_story(log, args.output / "story.md")
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--language", required=True, choices=("he", "en"))
    parser.add_argument("--instructions", required=True)
    parser.add_argument("--focus-seconds", type=float, default=20)
    parser.add_argument("--tolerance", type=int, default=2)
    parser.add_argument("--season-override", type=int, help="Use this season when the production-code prefix does not encode it")
    parser.add_argument("--allow-tail-ocr", action="store_true", help="Allow actual code OCR within a recorded closing search window when the slate match failed")
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--url", default="http://localhost:11434")
    args = parser.parse_args()
    if not 0 < args.focus_seconds <= 120 or not 0 <= args.tolerance <= 10:
        parser.error("Use a positive focus of at most 120 seconds and a tolerance of 0–10")
    print(json.dumps(asyncio.run(review(args)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
