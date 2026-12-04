"""
Module: core/parser.py
Owner: P1 (parsing/OCR/metadata/chunking)

Purpose:
Extract text from official VTU circular PDFs using PyMuPDF and RapidOCR
for scanned/image-based notices, with deterministic SHA-256 disk and
in-memory caching so OCR runs only once per PDF.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Union

import pymupdf as fitz

logger = logging.getLogger(__name__)

MIN_DIGITAL_CHARS = 50
OCR_DPI = 300
PARSER_CACHE_VERSION = "1"
OCR_CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / ".ocr_cache"
_GARBLED_CHARS_RE = re.compile(r"[@€£¢®±¥§«»`~]")

_ocr_engine = None
_MEMORY_CACHE: Dict[str, List[Dict[str, Any]]] = {}


def _get_ocr():
    """Lazily initialize and cache the RapidOCR engine."""
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _ocr_engine = RapidOCR()
    return _ocr_engine


def _ocr_page(page: fitz.Page) -> str:
    """Render a PyMuPDF page at 300 DPI and extract text via RapidOCR."""
    scale = OCR_DPI / 72.0
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale))
    img_bytes = pix.tobytes("png")
    ocr = _get_ocr()
    result, _ = ocr(img_bytes)
    if not result:
        return ""
    lines = [item[1].strip() for item in result if len(item) >= 2 and item[1]]
    return "\n".join(lines).strip()


def _sha256_file(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _materialize_pages(pages: List[Dict[str, Any]], file_name: str) -> List[Dict[str, Any]]:
    """Return fresh page dict copies with the requested file name."""
    return [
        {
            "file": file_name,
            "page": int(p["page"]),
            "text": str(p.get("text", "")),
            "mode": str(p.get("mode", "digital")),
        }
        for p in pages
    ]


def parse_pdf(pdf_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """
    Extract text page-by-page from a PDF file with SHA-256 caching.

    Uses PyMuPDF text extraction for digital pages and falls back to 300 DPI
    RapidOCR when a page has fewer than 50 extracted characters (or a garbled
    embedded text layer). Results are cached in memory and under
    `data/.ocr_cache/<sha256>.json`.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        List of page dicts:
        [{"file": str, "page": int, "text": str, "mode": "digital" | "scanned"}]
        Returns [] if the file is missing, unreadable, or corrupted.
    """
    path = Path(pdf_path)
    if not path.is_file():
        logger.warning("PDF file not found: %s", path)
        return []

    try:
        file_hash = _sha256_file(path)
    except Exception as exc:
        logger.warning("Failed to read PDF %s: %s", path, exc)
        return []

    mem_key = f"{PARSER_CACHE_VERSION}:{file_hash}"
    if mem_key in _MEMORY_CACHE:
        return _materialize_pages(_MEMORY_CACHE[mem_key], path.name)

    cache_file = OCR_CACHE_DIR / f"{file_hash}.json"
    if cache_file.is_file():
        try:
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
            if (
                isinstance(payload, dict)
                and payload.get("version") == PARSER_CACHE_VERSION
                and isinstance(payload.get("pages"), list)
            ):
                _MEMORY_CACHE[mem_key] = payload["pages"]
                return _materialize_pages(payload["pages"], path.name)
        except Exception as exc:
            logger.warning("Ignoring corrupt OCR cache %s: %s", cache_file, exc)

    pages: List[Dict[str, Any]] = []
    try:
        doc = fitz.open(path)
    except Exception as exc:
        logger.warning("Failed to open PDF %s: %s", path, exc)
        return []

    try:
        for idx in range(len(doc)):
            page_num = idx + 1
            try:
                page = doc[idx]
                raw_text = (page.get_text("text") or "").strip()
                has_garbled_layer = len(_GARBLED_CHARS_RE.findall(raw_text[:600])) >= 5
                if len(raw_text) < MIN_DIGITAL_CHARS or has_garbled_layer:
                    ocr_text = _ocr_page(page)
                    text = ocr_text if ocr_text else raw_text
                    mode = "scanned"
                else:
                    text = raw_text
                    mode = "digital"

                pages.append(
                    {
                        "file": path.name,
                        "page": page_num,
                        "text": text,
                        "mode": mode,
                    }
                )
            except Exception as exc:
                logger.warning("Failed to parse page %d of %s: %s", page_num, path.name, exc)
                pages.append(
                    {
                        "file": path.name,
                        "page": page_num,
                        "text": "",
                        "mode": "scanned",
                    }
                )
    finally:
        doc.close()

    if pages:
        _MEMORY_CACHE[mem_key] = pages
        try:
            OCR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp_file = cache_file.with_suffix(".json.tmp")
            tmp_file.write_text(
                json.dumps({"version": PARSER_CACHE_VERSION, "pages": pages}, ensure_ascii=False),
                encoding="utf-8",
            )
            tmp_file.replace(cache_file)
        except Exception as exc:
            logger.warning("Failed to write OCR cache %s: %s", cache_file, exc)

    return _materialize_pages(pages, path.name)
