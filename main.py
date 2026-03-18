"""
main.py  —  OCR Produksi Harian  API
Run:  uvicorn main:app --reload --port 8000
"""
from __future__ import annotations
import io, logging, time
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image

from zero_shot import read_crop, read_crop_with_confidence
from extractor import FormExtractor

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger("ocr-api")

# ─── App setup ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="OCR Produksi Harian API",
    description="Zero-shot handwriting recognition for KONTROL PROSES PRODUKSI HARIAN forms",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten for production
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Load extractors once ─────────────────────────────────────────────────────
ZONES_DIR = Path(__file__).parent / "zones"

EXTRACTORS: dict[str, FormExtractor] = {
    "produksi_harian": FormExtractor(
        ZONES_DIR / "produksi_harian.json",
        ocr_fn=read_crop,
        use_confidence=False,
    ),
    "produksi_harian_conf": FormExtractor(
        ZONES_DIR / "produksi_harian.json",
        ocr_fn=read_crop_with_confidence,
        use_confidence=True,
    ),
}

# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "service": "OCR Produksi Harian",
        "status":  "ready",
        "endpoints": [
            "POST /ocr/{form_type}",
            "GET  /form-types",
            "GET  /health",
        ],
    }


@app.get("/health")
def health():
    return {"status": "ok", "extractors": list(EXTRACTORS.keys())}


@app.get("/form-types")
def list_form_types():
    """List all available form types."""
    return {"form_types": list(EXTRACTORS.keys())}


@app.post("/ocr/{form_type}")
async def ocr_form(
    form_type: str,
    file: UploadFile = File(..., description="Scanned form image (JPG/PNG)"),
):
    """
    Upload a scanned form image and receive structured JSON.

    - **form_type**: one of the values from GET /form-types
    - **file**: multipart image upload
    """
    if form_type not in EXTRACTORS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown form_type '{form_type}'. Available: {list(EXTRACTORS.keys())}",
        )

    # Validate content type
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Only image files accepted")

    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        image = Image.open(io.BytesIO(content)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot read image: {e}")

    logger.info(f"Processing {file.filename} ({image.size[0]}×{image.size[1]}) as '{form_type}'")
    t0 = time.perf_counter()

    extractor = EXTRACTORS[form_type]
    result = extractor.extract(image)

    elapsed = round(time.perf_counter() - t0, 2)
    result["processing_time_s"] = elapsed
    result["source_file"] = file.filename
    result["image_size"] = {"w": image.size[0], "h": image.size[1]}

    logger.info(f"Done in {elapsed}s — {len(result['rows'])} rows extracted")

    return JSONResponse(content=result)


@app.post("/ocr/debug/{form_type}")
async def ocr_debug(
    form_type: str,
    file: UploadFile = File(...),
):
    """
    Debug endpoint: returns raw OCR text per field (no casting).
    Useful during zone calibration.
    """
    if form_type not in EXTRACTORS:
        raise HTTPException(status_code=400, detail=f"Unknown form_type '{form_type}'")

    content = await file.read()
    image = Image.open(io.BytesIO(content)).convert("RGB")
    extractor = EXTRACTORS[form_type]

    # Walk every zone and return raw text
    debug_out: dict = {"metadata_raw": {}, "rows_raw": [], "summary_raw": {}}
    config = extractor.config

    for key, zone in config.get("metadata_zones", {}).items():
        crop = extractor._crop(image, zone["region"])
        text, conf = extractor._read(crop)
        debug_out["metadata_raw"][key] = {"raw": text, "conf": conf}

    for row_def in config.get("rows", []):
        row_debug = {"row_id": row_def["row_id"], "fields": {}}
        for field_name, field_def in row_def.get("fields", {}).items():
            xr = field_def["x_range"]
            yr = row_def["y_range"]
            region = [xr[0], yr[0], xr[1], yr[1]]
            crop = extractor._crop(image, region)
            text, conf = extractor._read(crop)
            row_debug["fields"][field_name] = {"raw": text, "conf": conf}
        debug_out["rows_raw"].append(row_debug)

    for key, zone in config.get("summary_zones", {}).items():
        crop = extractor._crop(image, zone["region"])
        text, conf = extractor._read(crop)
        debug_out["summary_raw"][key] = {"raw": text, "conf": conf}

    return JSONResponse(content=debug_out)
