"""
Module: core/screenshot_ocr.py
Owner: P1 (screenshot upload & OCR preprocessing)

Purpose:
Validate uploaded screenshot images (PNG/JPG/JPEG), run RapidOCR safely,
assess whether extracted text is empty or noisy, and return structured
results without ever raising unhandled exceptions or producing a verdict.
"""
from __future__ import annotations

import io
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
SUPPORTED_PIL_FORMATS = {"PNG", "JPEG"}

LOW_CONFIDENCE_THRESHOLD = 0.65
MIN_READABLE_ALNUM_CHARS = 20
MAX_NOISE_CHAR_RATIO = 0.25

PHONE_ASPECT_RATIO_THRESHOLD = 1.65
MIN_PHONE_HEIGHT_PX = 700
PHONE_TOP_CROP_RATIO = 0.08
PHONE_BOTTOM_CROP_RATIO = 0.04

_UI_LINE_PATTERNS = [
    re.compile(r"^\d{1,2}:\d{2}(?:\s*[^\w\s]?\s*(?:am|pm|m))?$", re.IGNORECASE),
    re.compile(r"^(?:[\d=|]+\s*)?\d{1,3}%$"),
    re.compile(r"^vtubelagavi\+?$", re.IGNORECASE),
    re.compile(r"^\d+(?:\.\d+)?[km]?\s*followers$", re.IGNORECASE),
    re.compile(r"^pdf\s*reader$", re.IGNORECASE),
    re.compile(r"^read\s*more\.{0,3}$", re.IGNORECASE),
    re.compile(r"^forwarded(?:\s+many\s+times)?$", re.IGNORECASE),
    re.compile(r"^type\s+a\s+message$", re.IGNORECASE),
    re.compile(r"^\.{2,}$"),
]

_ocr_engine = None


def _get_ocr():
    """Lazily initialize and cache the RapidOCR engine."""
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _ocr_engine = RapidOCR()
    return _ocr_engine


def _validate_extension(filename: Optional[str]) -> Optional[str]:
    """Return an error string if filename has an unsupported extension, else None."""
    if not filename:
        return None
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return (
            f"Unsupported file type '{ext or 'unknown'}'. "
            "Please upload a PNG, JPG, or JPEG image."
        )
    return None


def _load_and_prepare_image(image_bytes: bytes, filename: Optional[str] = None):
    """
    Validate image bytes with Pillow, normalize orientation and color mode,
    and upscale small screenshots for better OCR readability.
    """
    from PIL import Image, ImageOps, UnidentifiedImageError

    if not image_bytes:
        raise ValueError("Uploaded image file is empty.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as probe:
            img_format = (probe.format or "").upper()
            probe.verify()
    except UnidentifiedImageError as exc:
        raise ValueError("Could not decode image: file is not a valid PNG or JPG image.") from exc
    except Exception as exc:
        raise ValueError(f"Corrupt or unreadable image: {exc}") from exc

    if img_format not in SUPPORTED_PIL_FORMATS:
        raise ValueError(
            f"Unsupported image format '{img_format or 'unknown'}'. "
            "Please upload a PNG, JPG, or JPEG image."
        )

    with Image.open(io.BytesIO(image_bytes)) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
            rgba = img.convert("RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.split()[3])
            img = background
        elif img.mode != "RGB":
            img = img.convert("RGB")
        else:
            img = img.copy()

    width, height = img.size
    if width <= 0 or height <= 0:
        raise ValueError("Uploaded image has invalid dimensions.")

    img = _crop_phone_ui(img)
    width, height = img.size

    if min(width, height) < 400 or max(width, height) < 600:
        resampling = getattr(getattr(Image, "Resampling", Image), "LANCZOS", Image.LANCZOS)
        img = img.resize((width * 2, height * 2), resampling)

    return img


def _crop_phone_ui(img):
    """
    Crop phone status bar / app header (top) and navigation bar (bottom)
    on tall phone screenshots without touching already-cropped notice images.
    """
    width, height = img.size
    if width > 0 and height >= MIN_PHONE_HEIGHT_PX and (height / width) >= PHONE_ASPECT_RATIO_THRESHOLD:
        top = int(height * PHONE_TOP_CROP_RATIO)
        bottom = int(height * (1.0 - PHONE_BOTTOM_CROP_RATIO))
        if bottom > top + 100:
            return img.crop((0, top, width, bottom))
    return img


def _is_ui_chrome_line(line: str) -> bool:
    """Return True if a line is unambiguous phone/app UI chrome."""
    s = line.strip()
    if not s:
        return True
    return any(pat.match(s) for pat in _UI_LINE_PATTERNS)


def assess_ocr_quality(text: str, scores: Sequence[float]) -> Tuple[bool, bool, List[str]]:
    """
    Determine whether extracted OCR text is empty or looks noisy.

    Returns:
        (is_empty, is_noisy, warnings)
    """
    stripped = (text or "").strip()
    if not stripped:
        return True, False, [
            "No text could be extracted from this screenshot. "
            "Please check the image by eye and paste or type the notice text manually."
        ]

    warnings: List[str] = []
    avg_conf = sum(scores) / len(scores) if scores else 0.0
    alnum_chars = re.findall(r"[A-Za-z0-9]", stripped)
    non_ws_chars = re.sub(r"\s+", "", stripped)
    noise_chars = re.findall(r"[^\w\s.,:/()\-&@#%+*'\"]", stripped)
    noise_ratio = (len(noise_chars) / len(non_ws_chars)) if non_ws_chars else 0.0

    is_noisy = False
    if scores and avg_conf < LOW_CONFIDENCE_THRESHOLD:
        is_noisy = True
    if len(alnum_chars) < MIN_READABLE_ALNUM_CHARS:
        is_noisy = True
    if noise_ratio > MAX_NOISE_CHAR_RATIO:
        is_noisy = True

    if is_noisy:
        warnings.append(
            "OCR output looks short or noisy (for example due to blur, low resolution, or cropping). "
            "Please check the extracted text against the screenshot by eye before clicking Verify Notice."
        )

    return False, is_noisy, warnings


def extract_text_from_screenshot(
    image_bytes: bytes,
    filename: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run OCR on an uploaded screenshot image safely.

    Never raises on bad inputs, unsupported types, missing OCR dependencies,
    or OCR failures; instead returns a structured dict with `ok=False` and `error`.
    """
    def _error_result(message: str) -> Dict[str, Any]:
        return {
            "ok": False,
            "text": "",
            "error": message,
            "is_empty": False,
            "is_noisy": False,
            "avg_confidence": 0.0,
            "line_count": 0,
            "warnings": [],
        }

    ext_err = _validate_extension(filename)
    if ext_err:
        return _error_result(ext_err)

    try:
        import numpy as np
        from PIL import Image  # noqa: F401
    except ImportError as exc:
        return _error_result(f"Missing image dependency: {exc}")

    try:
        img = _load_and_prepare_image(image_bytes, filename=filename)
    except ValueError as exc:
        return _error_result(str(exc))
    except Exception as exc:
        logger.warning("Unexpected error loading screenshot %s: %s", filename, exc)
        return _error_result(f"Could not read image: {exc}")

    try:
        ocr = _get_ocr()
    except ImportError as exc:
        return _error_result(
            f"OCR dependency is missing ({exc}). Install rapidocr-onnxruntime to enable screenshot OCR."
        )
    except Exception as exc:
        logger.warning("Failed to initialize OCR engine: %s", exc)
        return _error_result(f"Failed to initialize OCR engine: {exc}")

    try:
        raw_result, _ = ocr(np.array(img))
    except Exception as exc:
        logger.warning("OCR failed on %s: %s", filename, exc)
        return _error_result(f"OCR failed while reading the screenshot: {exc}")

    lines: List[str] = []
    scores: List[float] = []
    if raw_result:
        for item in raw_result:
            if len(item) >= 2 and item[1]:
                line = str(item[1]).strip()
                if line and not _is_ui_chrome_line(line):
                    lines.append(line)
                    if len(item) >= 3 and item[2] is not None:
                        try:
                            scores.append(float(item[2]))
                        except (TypeError, ValueError):
                            pass

    text = "\n".join(lines).strip()
    avg_conf = (sum(scores) / len(scores)) if scores else 0.0
    is_empty, is_noisy, warnings = assess_ocr_quality(text, scores)

    return {
        "ok": True,
        "text": text,
        "error": None,
        "is_empty": is_empty,
        "is_noisy": is_noisy,
        "avg_confidence": avg_conf,
        "line_count": len(lines),
        "warnings": warnings,
    }
