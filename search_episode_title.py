"""Run the episode-title search with local models from Video Subtitle Extractor."""

import argparse
from contextlib import redirect_stdout
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

from episode_title_finder import (
    Alias, Episode, Region, TextLine, find_episode_title, paddle_lines, save_evidence,
)
from locate_breaks import parse_duration


def region_arg(value):
    try:
        language, coords = value.split(":", 1)
        x0, y0, x1, y1 = map(float, coords.split(","))
        if language not in ("en", "he") or not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use en:x0,y0,x1,y1 or he:x0,y0,x1,y1 in normalized coordinates") from exc
    return Region(language, (x0, y0, x1, y1))


def load_hebrew_engines(extractor: Path, device: str):
    """Provide detector-plus-recognizer and recognition-only entry points."""
    sys.path.insert(0, str(extractor))
    from backend.tools.hebrew_confidence import ScoredPlanECascade, read_lines_with_confidence
    from paddleocr_hebrew import HebrewOCR

    providers = ["CPUExecutionProvider"]
    if device == "gpu:0":
        providers.insert(0, "CUDAExecutionProvider")
    models = extractor / "backend" / "models" / "hebrew"
    hebrew = HebrewOCR.word(models_dir=str(models), providers=providers)
    hebrew.rec = ScoredPlanECascade.from_cascade(hebrew.rec)

    def detect_and_read(image):
        for line in read_lines_with_confidence(hebrew, image):
            if line.get("bbox") and line.get("text"):
                yield TextLine(line["text"], tuple(map(int, line["bbox"])), float(line["conf"]))

    def read_crop(image):
        texts, scores = hebrew.rec.rec_crops_scored([image])
        if texts[0].strip():
            h, w = image.shape[:2]
            yield TextLine(texts[0], (0, 0, w, h), float(scores[0]))

    return detect_and_read, read_crop


def load_engines(extractor: Path, languages: set[str], device: str):
    models = extractor / "backend" / "models"
    engines = {}
    if "he" in languages:
        engines["he"], _ = load_hebrew_engines(extractor, device)
    if "en" in languages:
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddleocr import PaddleOCR

        detection = models / "V5" / "PP-OCRv5_mobile_det_infer"
        recognition = models / "V5" / "latin_PP-OCRv5_mobile_rec_infer"
        if not detection.is_dir() or not recognition.is_dir():
            raise ValueError("The extractor's local V5 detection and Latin recognition models are required")
        engines["en"] = paddle_lines(PaddleOCR(
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_detection_model_dir=str(detection),
            text_recognition_model_name="latin_PP-OCRv5_mobile_rec",
            text_recognition_model_dir=str(recognition),
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            text_rec_score_thresh=0,
            enable_mkldnn=False,
            device=device,
        ))
    return engines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("catalog", type=Path, help="JSON list of episode IDs, titles, and optional aliases")
    parser.add_argument("--extractor", required=True, type=Path)
    parser.add_argument("--window", required=True, nargs=2, type=parse_duration, metavar=("START", "END"))
    parser.add_argument("--region", required=True, action="append", type=region_arg)
    parser.add_argument("--interval", type=float, default=.5)
    parser.add_argument("--max-frames", type=int, default=240)
    parser.add_argument("--device", choices=("cpu", "gpu:0"), default="cpu")
    parser.add_argument("--evidence", type=Path, help="Save the strongest matched frame as a new PNG")
    args = parser.parse_args(argv)
    entries = json.loads(args.catalog.read_text(encoding="utf-8-sig"))
    catalog = [Episode(entry["id"], entry["title"],
                       tuple(Alias(**alias) for alias in entry.get("aliases", ())))
               for entry in entries]
    with redirect_stdout(sys.stderr):
        engines = load_engines(args.extractor.resolve(), {region.language for region in args.region},
                               args.device)
        result = find_episode_title(args.video, tuple(args.window), args.region, catalog, engines,
                                    interval=args.interval, max_frames=args.max_frames)
    if args.evidence and result.episode:
        save_evidence(args.video, result.candidates[0].strongest, args.evidence)
    print(json.dumps(asdict(result), ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
