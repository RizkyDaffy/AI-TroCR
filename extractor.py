"""
extractor.py
Reads a scanned KONTROL PROSES PRODUKSI HARIAN form image and returns
a structured JSON payload using zone-based region extraction.
"""
from __future__ import annotations
import json, re, logging
from pathlib import Path
from datetime import datetime
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

logger = logging.getLogger(__name__)


# ─── Image Pre-processing ─────────────────────────────────────────────────────

def preprocess_form(img: Image.Image) -> Image.Image:
    """
    Deskew, denoise, and enhance contrast for better OCR accuracy.
    Works well for phone-camera shots of paper forms.
    """
    # Convert PIL → OpenCV
    cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    # 1. Deskew using Hough lines
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=200)

    angle = 0.0
    if lines is not None:
        angles = []
        for rho, theta in lines[:20, 0]:
            deg = np.degrees(theta) - 90
            if abs(deg) < 10:  # only small corrections
                angles.append(deg)
        if angles:
            angle = float(np.median(angles))

    if abs(angle) > 0.3:
        h, w = cv_img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        cv_img = cv2.warpAffine(cv_img, M, (w, h),
                                 flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
        logger.debug(f"Deskewed by {angle:.2f}°")

    # 2. Denoise
    cv_img = cv2.fastNlMeansDenoisingColored(cv_img, None, 7, 7, 7, 21)

    # 3. Back to PIL and boost contrast
    img = Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))
    img = ImageEnhance.Contrast(img).enhance(1.6)
    img = ImageEnhance.Sharpness(img).enhance(1.4)

    return img


def preprocess_crop(crop: Image.Image) -> Image.Image:
    """Per-cell preprocessing: grayscale, threshold, slight upscale."""
    # Upscale small cells
    w, h = crop.size
    if w < 80:
        crop = crop.resize((w * 3, h * 3), Image.LANCZOS)
    elif w < 140:
        crop = crop.resize((w * 2, h * 2), Image.LANCZOS)

    # Convert to grayscale → binary threshold
    gray = crop.convert("L")
    cv_gray = np.array(gray)
    _, binary = cv2.threshold(cv_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Back to RGB (TrOCR expects 3-channel)
    return Image.fromarray(binary).convert("RGB")


# ─── Value Casting ────────────────────────────────────────────────────────────

_COMMON_OCR_ERRORS = {
    "O": "0", "o": "0", "l": "1", "I": "1",
    "S": "5", "s": "5", "Z": "2", "z": "2",
    "B": "8", "G": "6", "g": "9",
}

def cast_value(text: str, field_type: str) -> Any:
    text = text.strip()
    if not text:
        return None

    if field_type == "integer":
        # Fix common OCR misreads in digit strings
        cleaned = "".join(_COMMON_OCR_ERRORS.get(c, c) for c in text)
        digits = re.sub(r"[^0-9]", "", cleaned)
        return int(digits) if digits else None

    if field_type == "float":
        cleaned = "".join(_COMMON_OCR_ERRORS.get(c, c) for c in text)
        # Handle comma-as-decimal (e.g. "90,6")
        cleaned = cleaned.replace(",", ".")
        match = re.search(r"[\d]+\.?[\d]*", cleaned)
        return float(match.group()) if match else None

    if field_type == "date":
        for fmt in ["%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y", "%d/%m/%y"]:
            try:
                return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
            except ValueError:
                pass
        return text  # return raw if can't parse

    return text  # "text" type — return as-is


# ─── Main Extractor Class ─────────────────────────────────────────────────────

class FormExtractor:
    def __init__(self, zone_config_path: str | Path, ocr_fn, use_confidence: bool = False):
        """
        Args:
            zone_config_path: Path to the zones/*.json config file.
            ocr_fn: Callable (PIL.Image) → str  OR  (PIL.Image) → (str, float)
            use_confidence: If True, ocr_fn must return (text, confidence).
        """
        with open(zone_config_path) as f:
            self.config: dict = json.load(f)
        self.ocr = ocr_fn
        self.use_confidence = use_confidence

    # ── Geometry helpers ──────────────────────────────────────────────────────

    def _crop(self, img: Image.Image, region: list[float]) -> Image.Image:
        w, h = img.size
        x1, y1, x2, y2 = region
        left   = max(0, int(x1 * w))
        top    = max(0, int(y1 * h))
        right  = min(w, int(x2 * w))
        bottom = min(h, int(y2 * h))
        return img.crop((left, top, right, bottom))

    def _in_ignore_zone(self, cx: float, cy: float) -> bool:
        for zone in self.config.get("ignore_zones", []):
            zx1, zy1, zx2, zy2 = zone["region"]
            if zx1 <= cx <= zx2 and zy1 <= cy <= zy2:
                return True
        return False

    # ── OCR call with optional confidence ─────────────────────────────────────

    def _read(self, crop: Image.Image) -> tuple[str, float]:
        """Returns (text, confidence). Confidence defaults to 1.0 if not tracked."""
        processed = preprocess_crop(crop)
        if self.use_confidence:
            return self.ocr(processed)
        else:
            return self.ocr(processed), 1.0

    # ── Full extraction ────────────────────────────────────────────────────────

    def extract(self, image: Image.Image) -> dict:
        """
        Main entry point. Pass a full-form PIL image.
        Returns the complete structured JSON dict.
        """
        # Preprocess the whole form first
        image = preprocess_form(image)

        result = {
            "form_id":   self.config["form_id"],
            "extracted_at": datetime.utcnow().isoformat() + "Z",
            "metadata":  {},
            "rows":      [],
            "summary":   {},
            "warnings":  [],
        }

        # ── Metadata (shift, operator, etc.) ──────────────────────────────────
        for key, zone in self.config.get("metadata_zones", {}).items():
            crop = self._crop(image, zone["region"])
            text, conf = self._read(crop)
            value = cast_value(text, zone.get("type", "text"))
            result["metadata"][key] = value
            if conf < 0.5:
                result["warnings"].append(f"Low confidence on metadata field '{key}' ({conf:.2f})")

        # ── Data rows ─────────────────────────────────────────────────────────
        for row_def in self.config.get("rows", []):
            record: dict[str, Any] = {
                "row_id":    row_def["row_id"],
                "label":     row_def["label"],
                "model_code": row_def.get("model_code", ""),
                "confidence": {},
            }
            all_null = True

            for field_name, field_def in row_def.get("fields", {}).items():
                xr = field_def["x_range"]
                yr = row_def["y_range"]
                region = [xr[0], yr[0], xr[1], yr[1]]

                # Centre-point ignore check
                cx = (xr[0] + xr[1]) / 2
                cy = (yr[0] + yr[1]) / 2
                if self._in_ignore_zone(cx, cy):
                    continue

                crop = self._crop(image, region)
                text, conf = self._read(crop)
                value = cast_value(text, field_def.get("type", "text"))
                record[field_name] = value
                record["confidence"][field_name] = conf

                if value not in (None, 0, ""):
                    all_null = False

                if conf < 0.5 and field_def.get("required"):
                    result["warnings"].append(
                        f"Row {row_def['row_id']} field '{field_name}' low confidence ({conf:.2f}) — raw: '{text}'"
                    )

            # Skip rows with zero handwriting detected
            if all_null:
                logger.debug(f"Row {row_def['row_id']} appears empty — skipping")
                continue

            # ── Derived / computed fields ─────────────────────────────────────
            total  = record.get("act_total")  or 0
            ok     = record.get("act_ok")     or 0
            ng_a   = record.get("ng_awal")    or 0
            ng_p   = record.get("ng_proses")  or 0

            record["ng_total"]  = ng_a + ng_p
            record["ok_rasio"]  = round((ok / total * 100), 3) if total > 0 else None
            record["efisiensi"] = None  # filled by business layer if needed

            result["rows"].append(record)

        # ── Summary zones (OK%, EPF, GSPH, totals) ────────────────────────────
        for key, zone in self.config.get("summary_zones", {}).items():
            crop = self._crop(image, zone["region"])
            text, conf = self._read(crop)
            result["summary"][key] = cast_value(text, zone.get("type", "float"))

        return result
