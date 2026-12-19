"""Unit tests for core/screenshot_ocr.py."""
import io
from unittest.mock import patch

from PIL import Image, ImageDraw

from core.screenshot_ocr import (
    _crop_phone_ui,
    _is_ui_chrome_line,
    assess_ocr_quality,
    extract_text_from_screenshot,
)


def _make_image_bytes(fmt: str = "PNG", mode: str = "RGB", size=(400, 120), text: str = "") -> bytes:
    img = Image.new(mode, size, color=(255, 255, 255) if "RGB" in mode else 255)
    if text:
        draw = ImageDraw.Draw(img)
        fill = (0, 0, 0) if "RGB" in mode else 0
        draw.text((20, 40), text, fill=fill)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_unsupported_extension_returns_error():
    res = extract_text_from_screenshot(b"not-an-image", filename="notice.pdf")
    assert res["ok"] is False
    assert "Unsupported file type" in res["error"]
    assert res["text"] == ""


def test_empty_bytes_returns_error():
    res = extract_text_from_screenshot(b"", filename="empty.png")
    assert res["ok"] is False
    assert "empty" in res["error"].lower()


def test_corrupt_image_bytes_returns_error():
    res = extract_text_from_screenshot(b"not really png bytes", filename="bad.png")
    assert res["ok"] is False
    assert res["error"]
    assert res["text"] == ""


def test_spoofed_format_returns_error():
    # WEBP bytes named .png should be rejected cleanly
    img = Image.new("RGB", (50, 50), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="WEBP")
    res = extract_text_from_screenshot(buf.getvalue(), filename="fake.png")
    assert res["ok"] is False
    assert "Unsupported image format" in res["error"]


def test_missing_ocr_dependency_returns_error():
    img_bytes = _make_image_bytes("PNG", text="VTU Notice")
    with patch("core.screenshot_ocr._get_ocr", side_effect=ImportError("No module named rapidocr_onnxruntime")):
        res = extract_text_from_screenshot(img_bytes, filename="notice.png")
    assert res["ok"] is False
    assert "OCR dependency is missing" in res["error"]


def test_ocr_runtime_failure_returns_error():
    img_bytes = _make_image_bytes("JPEG", text="VTU Notice")

    def _boom(_arr):
        raise RuntimeError("ONNX runtime crash")

    with patch("core.screenshot_ocr._get_ocr", return_value=_boom):
        res = extract_text_from_screenshot(img_bytes, filename="notice.jpg")
    assert res["ok"] is False
    assert "OCR failed" in res["error"]


def test_blank_image_warns_empty():
    img_bytes = _make_image_bytes("PNG", size=(500, 300))
    with patch("core.screenshot_ocr._get_ocr", return_value=lambda _arr: (None, 0.01)):
        res = extract_text_from_screenshot(img_bytes, filename="blank.png")
    assert res["ok"] is True
    assert res["is_empty"] is True
    assert res["text"] == ""
    assert any("check the image by eye" in w.lower() for w in res["warnings"])


def test_noisy_low_confidence_warns():
    is_empty, is_noisy, warnings = assess_ocr_quality("VTU Circular 2026 Exam Notice", [0.40, 0.45])
    assert is_empty is False
    assert is_noisy is True
    assert len(warnings) == 1
    assert "by eye" in warnings[0].lower()


def test_rgba_png_and_valid_ocr_succeeds():
    img_bytes = _make_image_bytes("PNG", mode="RGBA", size=(800, 600), text="VTU")
    fake_raw = [
        ([[0, 0], [100, 0], [100, 20], [0, 20]], "VTU Circular Ref. No. VTU/BGM/2026/781", 0.94),
        ([[0, 30], [100, 30], [100, 50], [0, 50]], "Examinations postponed to 12.12.2026.", 0.91),
    ]
    with patch("core.screenshot_ocr._get_ocr", return_value=lambda _arr: (fake_raw, 0.05)):
        res = extract_text_from_screenshot(img_bytes, filename="notice.PNG")
    assert res["ok"] is True
    assert res["is_empty"] is False
    assert res["is_noisy"] is False
    assert res["warnings"] == []
    assert "VTU/BGM/2026/781" in res["text"]
    assert res["line_count"] == 2


def test_crop_phone_ui_only_crops_tall_screenshots():
    tall = Image.new("RGB", (720, 1600), color=(255, 255, 255))
    cropped = _crop_phone_ui(tall)
    assert cropped.size[0] == 720
    assert cropped.size[1] < 1600

    square = Image.new("RGB", (1024, 952), color=(255, 255, 255))
    unchanged = _crop_phone_ui(square)
    assert unchanged.size == (1024, 952)


def test_ui_chrome_lines_are_filtered():
    assert _is_ui_chrome_line("7:23 PM") is True
    assert _is_ui_chrome_line("4=| 34%") is True
    assert _is_ui_chrome_line("VTUBelagavi+") is True
    assert _is_ui_chrome_line("242Kfollowers") is True
    assert _is_ui_chrome_line("PDF reader") is True
    assert _is_ui_chrome_line("Ref. No. VTU/BGM/Reg(E)/2026/335") is False
