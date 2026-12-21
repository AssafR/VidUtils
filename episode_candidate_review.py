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


def collect_evidence(events, allow_tail_ocr=False):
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
            opening = [payload]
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
        for observation in result.get("observations", []):
            for line in observation["lines"]:
                observations.append({"seconds": observation["seconds"], "text": line["text"],
                                     "confidence": round(line["confidence"], 3), "language": result["language"],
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


async def review(args):
    with args.trace.open(encoding="utf-8") as stream:
        guide, opening, closing, reference, observations, closing_window, pattern_codes = collect_evidence(
            read_events(stream), getattr(args, "allow_tail_ocr", False))
    args.output.mkdir(parents=True, exist_ok=True)
    log = args.output / "trace.jsonl"
    if log.exists():
        raise FileExistsError(log)
    guide_path = args.output / "guide.json"
    guide_path.write_text(json.dumps(guide, ensure_ascii=False), encoding="utf-8")
    server = make_server(guide=guide_path, closing_reference=reference)
    season_override = getattr(args, "season_override", None)
    code_pattern = r"\d+[A-Z]+[0-9IOSZ]{2}" if season_override is None else r"[A-Z0-9]*[A-Z][0-9IOSZ]{2}"
    raw_codes = sorted(pattern_codes or {obs["text"].strip().upper() for obs in observations
                        if obs["language"] == "en" and re.fullmatch(code_pattern, obs["text"].strip().upper())
                        and (any(abs(obs["seconds"] - match["seconds"]) <= 2 for match in closing) if closing else
                             closing_window[0] <= obs["seconds"] <= closing_window[1])})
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
        run_ids = [run["id"] for run in runs] + ["unresolved"]
        reviews = []
        translation_reviews = []
        language_name = {"he": "Hebrew", "en": "English"}[args.language]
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
            try:
                decision = await chat(trace, prompt, {"guide_title": episode["title"], "ocr_runs": runs,
                    "translation_comparison": comparison}, schema, False)
                reviews.append({"episode": episode, **decision})
            except (ValueError, TypeError):
                continue
        prompt = (f"Identify the episode using the supplied season guide, timestamped {language_name} OCR runs and production-code candidates.\n"
                  "The text runs list groups adjacent similar OCR reads, with relative time from the opening landmark. Each run has an ID and actual text variants. "
                  "The episode title is a short isolated phrase, typically in quotation marks, near the landmark. Actor names and dialogue are distractors. "
                  "First examine the short episode titles in the code neighborhood. For each plausible title run, identify distinctive words, translate them, "
                  "and compare the meaning to the English guide titles. Translated titles may be playful or idiomatic. The code gives an approximate neighborhood, "
                  "not proof; choose a run whose actual words support a particular title. Choose the actual run ID and episode ID. If nothing supports the episode, "
                  "choose unresolved. Code-only guessing or inventing words is unacceptable. Explain the semantic match and identify relevant dialogue distractors. "
                  "Return only the requested JSON fields. " + args.instructions + " "
                  "Individual candidate reviews independently compared each guide title with the actual OCR. Prefer a supported lexical or semantic match from those reviews, "
                  "and explain it. Also inspect the independently generated translations and deterministic character differences. "
                  "For a plausible OCR error, identify the actual and proposed characters and explain how the proposed phrase matches the guide. "
                  "The translation suggestions may be incorrect; use the score together with meaning, title position and production code. "
                  "Do not treat a generated translation as observed text.")
        schema = {"type": "object", "properties": {"episode_id": {"enum": [entry["id"] for entry in guide] + ["unresolved"]},
                  "title_run_id": {"enum": run_ids}, "raw_code": {"enum": raw_codes + ["unresolved"]},
                  "explanation": {"type": "string"}}, "required": ["episode_id", "title_run_id", "raw_code", "explanation"]}
        selection = await chat(trace, prompt, {"guide": guide, "opening_landmark": opening, "closing_landmark": closing,
                               "closing_tail_window": closing_window if not closing else None,
                               f"{language_name.lower()}_text_runs": runs, "production_code_candidates": candidates,
                               "individual_candidate_reviews": reviews,
                               "translation_comparisons": translation_reviews}, schema, True)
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
