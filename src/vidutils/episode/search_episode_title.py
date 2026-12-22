"""Run the episode-title search with local models from Video Subtitle Extractor."""

import os
from pathlib import Path
import sys

from vidutils.episode.episode_title_finder import TextLine, find_episode_title, paddle_lines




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
