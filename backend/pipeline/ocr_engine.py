"""Pluggable offline OCR engine returning word tokens + pixel & 0..1000 bboxes.

Supports:
  - PyMuPDF native text/bbox extraction (digital PDFs)
  - EasyOCR (uses locally cached weights in ~/.EasyOCR/model — 100% offline!)
  - Tesseract OCR (if binary is installed on the host)
"""

from __future__ import annotations

import logging
import shutil
import threading
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

from backend.core.schemas import WordToken

logger = logging.getLogger(__name__)

_EASYOCR_LOCK = threading.Lock()
_EASYOCR_READER = None


def normalize_bbox(bbox: List[int], width: int, height: int) -> List[int]:
    """Normalize pixel bbox [x1, y1, x2, y2] to LayoutLMv3 0..1000 coordinate space."""
    w = max(1, width)
    h = max(1, height)
    x1 = max(0, min(1000, int(round(1000.0 * bbox[0] / w))))
    y1 = max(0, min(1000, int(round(1000.0 * bbox[1] / h))))
    x2 = max(0, min(1000, int(round(1000.0 * bbox[2] / w))))
    y2 = max(0, min(1000, int(round(1000.0 * bbox[3] / h))))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def _get_easyocr_reader(offline_mode: bool = True):
    global _EASYOCR_READER
    with _EASYOCR_LOCK:
        if _EASYOCR_READER is not None:
            return _EASYOCR_READER
        import easyocr

        model_dir = Path.home() / ".EasyOCR" / "model"
        # download_enabled=False guarantees 100% offline operation when cached
        has_local = model_dir.exists() and any(model_dir.glob("*.pth"))
        download_enabled = (not offline_mode) or (not has_local)
        if offline_mode and not has_local:
            raise RuntimeError(
                "EasyOCR model weights are not cached locally in ~/.EasyOCR/model. "
                "Disable offline mode once to download them or use Tesseract / digital PDFs."
            )
        logger.info("Initializing EasyOCR reader (cpu, download_enabled=%s)", download_enabled)
        _EASYOCR_READER = easyocr.Reader(
            ["en"],
            gpu=False,
            verbose=False,
            download_enabled=download_enabled,
        )
        return _EASYOCR_READER


def _split_line_box_into_words(
    text: str,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    conf: float,
    img_w: int,
    img_h: int,
) -> List[WordToken]:
    """Split a line-level OCR box proportionally by character length into word-level boxes."""
    parts = [p for p in text.strip().split() if p]
    if not parts:
        return []
    if len(parts) == 1:
        bbox = [
            max(0, min(img_w - 1, x1)),
            max(0, min(img_h - 1, y1)),
            max(1, min(img_w, x2)),
            max(1, min(img_h, y2)),
        ]
        return [
            WordToken(
                text=parts[0],
                bbox=bbox,
                bbox_norm=normalize_bbox(bbox, img_w, img_h),
                confidence=float(conf),
            )
        ]

    total_chars = sum(len(p) for p in parts) + max(0, len(parts) - 1)
    width = max(1, x2 - x1)
    cursor = 0
    tokens: List[WordToken] = []
    for i, word in enumerate(parts):
        start_frac = cursor / float(total_chars)
        end_frac = (cursor + len(word)) / float(total_chars)
        wx1 = max(0, min(img_w - 1, int(round(x1 + start_frac * width))))
        wx2 = max(wx1 + 1, min(img_w, int(round(x1 + end_frac * width))))
        bbox = [wx1, max(0, min(img_h - 1, y1)), wx2, max(1, min(img_h, y2))]
        tokens.append(
            WordToken(
                text=word,
                bbox=bbox,
                bbox_norm=normalize_bbox(bbox, img_w, img_h),
                confidence=float(conf),
            )
        )
        cursor += len(word) + (1 if i < len(parts) - 1 else 0)
    return tokens


def _run_easyocr(image: Image.Image, offline_mode: bool) -> List[WordToken]:
    reader = _get_easyocr_reader(offline_mode=offline_mode)
    arr = np.array(image)
    h, w = arr.shape[:2]

    # paragraph=False preserves fine line boxes suitable for layout & table analysis
    results = reader.readtext(
        arr,
        detail=1,
        paragraph=False,
        width_ths=0.5,
        add_margin=0.05,
    )
    tokens: List[WordToken] = []
    for item in results:
        quad, text, conf = item
        if not text or not str(text).strip():
            continue
        xs = [pt[0] for pt in quad]
        ys = [pt[1] for pt in quad]
        x1, y1 = int(round(min(xs))), int(round(min(ys)))
        x2, y2 = int(round(max(xs))), int(round(max(ys)))
        tokens.extend(_split_line_box_into_words(str(text), x1, y1, x2, y2, float(conf), w, h))
    return tokens


def _run_tesseract(image: Image.Image) -> List[WordToken]:
    import pytesseract

    cmd = pytesseract.pytesseract.tesseract_cmd
    if not (shutil.which(cmd) or (Path(cmd).exists() if cmd else False)):
        raise RuntimeError(
            "Tesseract executable not found on PATH. Install Tesseract OCR or switch OCR engine to 'easyocr' or 'auto'."
        )
    w, h = image.size
    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    tokens: List[WordToken] = []
    n = len(data.get("text", []))
    for i in range(n):
        text = str(data["text"][i]).strip()
        if not text:
            continue
        try:
            conf_raw = float(data["conf"][i])
        except Exception:
            conf_raw = -1.0
        if conf_raw < 0:
            continue
        x1 = max(0, int(data["left"][i]))
        y1 = max(0, int(data["top"][i]))
        x2 = max(x1 + 1, min(w, x1 + int(data["width"][i])))
        y2 = max(y1 + 1, min(h, y1 + int(data["height"][i])))
        bbox = [x1, y1, x2, y2]
        tokens.append(
            WordToken(
                text=text,
                bbox=bbox,
                bbox_norm=normalize_bbox(bbox, w, h),
                confidence=round(max(0.0, min(1.0, conf_raw / 100.0)), 4),
            )
        )
    return tokens


def extract_words(
    image: Image.Image,
    engine: str = "auto",
    native_words: Optional[List[Tuple[str, List[int], float]]] = None,
    offline_mode: bool = True,
) -> Tuple[List[WordToken], str]:
    """Extract word tokens and bounding boxes from a page image.

    Returns: (tokens, engine_actually_used)
    """
    w, h = image.size
    engine = (engine or "auto").lower().strip()

    if engine == "pymupdf":
        if native_words:
            tokens = [
                WordToken(
                    text=t,
                    bbox=b,
                    bbox_norm=normalize_bbox(b, w, h),
                    confidence=c,
                )
                for t, b, c in native_words
            ]
            return tokens, "pymupdf"
        raise RuntimeError("PyMuPDF native extraction only applies to digital PDFs with embedded text.")

    if engine == "auto" and native_words and len(native_words) >= 5:
        tokens = [
            WordToken(
                text=t,
                bbox=b,
                bbox_norm=normalize_bbox(b, w, h),
                confidence=c,
            )
            for t, b, c in native_words
        ]
        return tokens, "pymupdf"

    if engine == "tesseract":
        return _run_tesseract(image), "tesseract"

    if engine == "easyocr":
        return _run_easyocr(image, offline_mode=offline_mode), "easyocr"

    # Auto fallback chain for scanned PDFs / images
    errors = []
    try:
        tokens = _run_easyocr(image, offline_mode=offline_mode)
        if tokens:
            return tokens, "easyocr"
    except Exception as exc:
        errors.append(f"easyocr: {exc}")

    try:
        tokens = _run_tesseract(image)
        if tokens:
            return tokens, "tesseract"
    except Exception as exc:
        errors.append(f"tesseract: {exc}")

    if native_words:
        tokens = [
            WordToken(text=t, bbox=b, bbox_norm=normalize_bbox(b, w, h), confidence=c)
            for t, b, c in native_words
        ]
        return tokens, "pymupdf"

    raise RuntimeError("No OCR engine succeeded. " + " | ".join(errors))
