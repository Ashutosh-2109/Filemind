"""CPU-only RapidOCR fallback engine for scanned or image-only PDF pages."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
import pymupdf

_OCR_LOCK = threading.Lock()
_OCR_INSTANCE: Any | None = None


def _get_rapid_ocr() -> Any:
    """Lazily initialize a thread-safe RapidOCR ONNX CPU engine once per process."""
    global _OCR_INSTANCE
    with _OCR_LOCK:
        if _OCR_INSTANCE is None:
            from rapidocr_onnxruntime import RapidOCR

            _OCR_INSTANCE = RapidOCR()
        return _OCR_INSTANCE


def page_has_visual_content(page: pymupdf.Page) -> bool:
    """Return True if a zero-text PDF page actually contains images, drawings, or XObjects."""
    try:
        if page.get_images(full=False):
            return True
    except Exception:
        pass
    try:
        if page.get_drawings():
            return True
    except Exception:
        pass
    try:
        if page.get_xobjects():
            return True
    except Exception:
        pass
    return False


def ocr_pdf_page(
    page: pymupdf.Page,
    *,
    dpi: int = 150,
    min_confidence: float = 0.45,
) -> str:
    """Render a single PDF page to RGB bitmap and run RapidOCR on CPU."""
    pix = page.get_pixmap(dpi=max(72, dpi), alpha=False)
    if pix.width <= 0 or pix.height <= 0 or not pix.samples:
        return ""
    img_arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
        pix.height, pix.width, pix.n
    )
    engine = _get_rapid_ocr()
    result, _elapsed = engine(img_arr)
    if not result:
        return ""

    lines: list[str] = []
    for item in result:
        if len(item) < 3:
            continue
        text = str(item[1]).strip()
        try:
            score = float(item[2])
        except (TypeError, ValueError):
            score = 1.0
        if text and score >= min_confidence:
            lines.append(text)
    return "\n".join(lines).strip()
