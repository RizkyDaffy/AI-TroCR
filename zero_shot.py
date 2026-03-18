"""
zero_shot.py
Zero-shot handwriting OCR using Microsoft TrOCR.
No training data required — works out of the box.
"""
from __future__ import annotations
import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import logging

logger = logging.getLogger(__name__)

# ─── Model singleton (loaded once at startup) ──────────────────────────────────
_processor: TrOCRProcessor | None = None
_model: VisionEncoderDecoderModel | None = None
_device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_model() -> tuple[TrOCRProcessor, VisionEncoderDecoderModel]:
    global _processor, _model
    if _processor is None or _model is None:
        logger.info("Loading TrOCR model… (first call only, ~1 min)")
        _processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
        _model = VisionEncoderDecoderModel.from_pretrained(
            "microsoft/trocr-base-handwritten"
        ).to(_device)
        _model.eval()
        logger.info(f"TrOCR ready on {_device}")
    return _processor, _model


# ─── Public API ────────────────────────────────────────────────────────────────

def read_crop(img: Image.Image, min_size: int = 8) -> str:
    """
    OCR a single PIL image crop.

    Args:
        img: PIL Image (RGB). Pass the already-cropped region.
        min_size: Skip crops smaller than this (px). Avoids noise on tiny cells.

    Returns:
        Raw OCR string, stripped. Empty string if the crop is blank/too small.
    """
    w, h = img.size
    if w < min_size or h < min_size:
        return ""

    # Ensure RGB
    if img.mode != "RGB":
        img = img.convert("RGB")

    # Upscale very small crops so the model has enough pixels to work with
    if w < 64 or h < 32:
        scale = max(64 / w, 32 / h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

    processor, model = _load_model()

    pixel_values = processor(img, return_tensors="pt").pixel_values.to(_device)
    with torch.no_grad():
        generated_ids = model.generate(
            pixel_values,
            max_new_tokens=64,
            num_beams=4,           # beam search for better accuracy
            early_stopping=True,
        )
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return text.strip()


def read_crop_with_confidence(img: Image.Image) -> tuple[str, float]:
    """
    Returns (text, confidence_score 0.0-1.0).
    Confidence is a rough estimate based on generation scores.
    """
    w, h = img.size
    if w < 8 or h < 8:
        return "", 0.0

    if img.mode != "RGB":
        img = img.convert("RGB")

    if w < 64 or h < 32:
        scale = max(64 / w, 32 / h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

    processor, model = _load_model()

    pixel_values = processor(img, return_tensors="pt").pixel_values.to(_device)
    with torch.no_grad():
        outputs = model.generate(
            pixel_values,
            max_new_tokens=64,
            num_beams=4,
            early_stopping=True,
            output_scores=True,
            return_dict_in_generate=True,
        )

    text = processor.batch_decode(outputs.sequences, skip_special_tokens=True)[0].strip()

    # Rough confidence: average of top-beam probabilities
    if outputs.scores:
        import torch.nn.functional as F
        probs = [F.softmax(s, dim=-1).max().item() for s in outputs.scores]
        confidence = sum(probs) / len(probs) if probs else 0.5
    else:
        confidence = 0.5

    return text, round(confidence, 3)
