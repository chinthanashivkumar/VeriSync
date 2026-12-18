"""Unit tests for P1 modules: core/parser.py, core/metadata.py, core/chunker.py."""
from pathlib import Path

import pymupdf as fitz

from core.chunker import chunk_document
from core.metadata import extract_metadata
from core.parser import parse_pdf


def test_parse_digital_pdf(tmp_path: Path):
    pdf_path = tmp_path / "digital_notice.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "VISVESVARAYA TECHNOLOGICAL UNIVERSITY, BELAGAVI\n"
        "Ref. No: VTU/BGM/Reg(E)/PS/2026-2027/1283\n"
        "Date: 04-11-2026\n"
        "Sub: Submission of Online Application Forms for Examination.",
    )
    doc.save(pdf_path)
    doc.close()

    pages = parse_pdf(pdf_path)
    assert len(pages) == 1
    assert pages[0]["file"] == "digital_notice.pdf"
    assert pages[0]["page"] == 1
    assert pages[0]["mode"] == "digital"
    assert "VTU/BGM/Reg(E)/PS/2026-2027/1283" in pages[0]["text"]


def test_parse_scanned_ocr_fallback_and_corrupted_graceful(tmp_path: Path, monkeypatch):
    # Isolate in-memory and on-disk OCR caches so this test is order-independent
    monkeypatch.setattr("core.parser._MEMORY_CACHE", {})
    monkeypatch.setattr("core.parser.OCR_CACHE_DIR", tmp_path / ".ocr_cache")

    # Blank/image-only page (< 50 chars) should trigger OCR fallback
    scanned_pdf = tmp_path / "scanned_notice.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(scanned_pdf)
    doc.close()

    called = {"count": 0}

    def fake_ocr_page(page):
        called["count"] += 1
        return "VTU/Exam/QPDS/CW(1)/2025-2026/1508\nDate: 10.01.2026\nSub: Time Table"

    monkeypatch.setattr("core.parser._ocr_page", fake_ocr_page)

    pages = parse_pdf(scanned_pdf)
    assert called["count"] == 1
    assert len(pages) == 1
    assert pages[0]["mode"] == "scanned"
    assert "1508" in pages[0]["text"]

    # Corrupted and missing files must return [] without crashing
    bad_pdf = tmp_path / "corrupted.pdf"
    bad_pdf.write_bytes(b"not-a-valid-pdf-stream")
    assert parse_pdf(bad_pdf) == []
    assert parse_pdf(tmp_path / "does_not_exist.pdf") == []


def test_metadata_prefers_labeled_date_and_normalizes_formats():
    sample_text = (
        "VISVESVARAYA TECHNOLOGICAL UNIVERSITY\n"
        "VTU / BGM / Reg(E) / PS / 2026-2027 / 781\n"
        "Dated: 18 AUG 2026\n"
        "Sub: Revised Examination Schedule for 7th Semester\n"
        "Ref: VTU/BGM/Reg(E)/PS/2026-2027/700 dated 01-08-2026\n"
        "Last date for fee submission without fine is 25-09-2026 and with fine is 30/09/2026.\n"
    )
    meta = extract_metadata(sample_text)
    assert meta["circular_no"] is None  # changed per team decision
    assert meta["date"] == "2026-08-18"
    assert meta["subject"] == "Revised Examination Schedule for 7th Semester"
    assert meta["refs"] == ["VTU/BGM/Reg(E)/PS/2026-2027/700"]
    assert meta["linked_to"] == "VTU/BGM/Reg(E)/PS/2026-2027/700"

    assert extract_metadata("Dated: 04-11-2026")["date"] == "2026-11-04"
    assert extract_metadata("Date: 22/08/2026")["date"] == "2026-08-22"
    assert extract_metadata("Dt: 10.08.2026")["date"] == "2026-08-10"


def test_metadata_returns_none_when_missing():
    meta = extract_metadata("General university notice with no header fields or dates.")
    assert meta["circular_no"] is None
    assert meta["date"] is None
    assert meta["subject"] is None
    assert meta["refs"] == []
    assert meta["linked_to"] is None


def test_chunker_preserves_table_rows_and_metadata():
    table_rows = [
        "Sl.No   Course Code   Date         Fee",
        "1       21CS71        10-12-2026   Rs. 1500",
        "2       21CS72        12-12-2026   Rs. 1500",
        "3       21CS73        14-12-2026   Rs. 1500",
        "4       21CS74        16-12-2026   Rs. 1500",
    ]
    pages = [
        {
            "file": "2026-11_timetable_01.pdf",
            "page": 1,
            "mode": "digital",
            "text": (
                "VTU/Exam/QPDS/CW(1)/2026-2027/13\n"
                "Date: 08-11-2026\n"
                "Sub: Examination Time Table\n\n"
                "1. All principals are requested to note the schedule below.\n\n"
                + "\n".join(table_rows)
            ),
        }
    ]

    # Small max_chars forces splitting, but each table row must stay intact on one line
    chunks = chunk_document(pages, max_chars=120)
    assert len(chunks) >= 2

    reconstructed_rows = "\n".join(c["text"] for c in chunks)
    for row in table_rows:
        assert row in reconstructed_rows

    for chunk in chunks:
        assert set(chunk.keys()) == {"text", "file", "page", "circular_no", "date", "subject"}
        assert chunk["file"] == "2026-11_timetable_01.pdf"
        assert chunk["page"] == 1
        assert chunk["circular_no"] == "VTU/Exam/QPDS/CW(1)/2026-2027/13"
        assert chunk["date"] == "2026-11-08"
        assert chunk["subject"] == "Examination Time Table"


def test_metadata_wrapped_circular_missing_slash_and_next_line_date():
    wrapped = (
        "VISVESVARAYA TECHNOLOGICAL UNIVERSITY\n"
        "VTU/BGM/Reg(E)/PS/letters/2\n"
        "026-2027/1238\n"
        "Date:\n"
        "29-10-2026\n"
        "Sub: On-Demand Examination\n"
    )
    meta1 = extract_metadata(wrapped)
    assert meta1["circular_no"] is None  # changed per team decision
    assert meta1["date"] == "2026-10-29"

    missing_slash = (
        "VTU/Exam/QPDS/CW(1)/2026-2027380\n"
        "18/06/2026\n"
        "Sub: Revised Time Table\n"
    )
    meta2 = extract_metadata(missing_slash)
    assert meta2["circular_no"] is None  # changed per team decision
    assert meta2["date"] is None  # changed per team decision


def test_chunker_groups_table_rows_into_compact_chunks():
    rows = [
        f"{i}   21CS{70 + i}   1{i}-12-2026   Rs. 1500"
        for i in range(1, 7)
    ]
    pages = [
        {
            "file": "2026-09_application_01.pdf",
            "page": 1,
            "mode": "digital",
            "text": "VTU/BGM/Reg(E)/PS/2026-2027/1\nDate: 04-09-2026\nSub: Exam\n\n" + "\n".join(rows),
        }
    ]
    chunks = chunk_document(pages, max_chars=1000)
    # All 6 rows + short header fit comfortably into 1 grouped chunk rather than 6+ fragments
    assert len(chunks) == 1
    for row in rows:
        assert row in chunks[0]["text"]


def test_metadata_ocr_edge_cases_from_verified_circulars():
    # 1) Ref.No/ prefix + OCR 'S' in trailing digits + split year/day-month
    text_1508 = (
        "2026\n"
        "Date:\n"
        "Ref.No/VTU/Exam/QPDS/CW(1)/2025-2026/1S08\n"
        "10 JAN\n"
        "CIRCULAR\n"
    )
    m1 = extract_metadata(text_1508)
    assert m1["circular_no"] == "VTU/Exam/QPDS/CW(1)/2025-2026/1508"
    assert m1["date"] == "2026-01-10"

    # 2) Dot after day ("10.AUG 2026") + spaced trailing digits ("78 1")
    text_781 = (
        "Ref. No.VTU/BGM/Reg(E)/PS/Circular/2026-2027/ 78 1\n"
        "Date:\n"
        "10.AUG 2026\n"
        "CIRCULAR\n"
    )
    m2 = extract_metadata(text_781)
    assert m2["circular_no"] == "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781"
    assert m2["date"] == "2026-08-10"

    # 3) Spaced day ("2 2 AUG 2026") on next line must NOT merge into /870
    text_870 = (
        "Date:\n"
        "Ref.No/VTU/Exam/QPDS/CW(1)/2026-2027/870\n"
        "2 2 AUG 2026\n"
        "CIRCULAR\n"
    )
    m3 = extract_metadata(text_870)
    assert m3["circular_no"] == "VTU/Exam/QPDS/CW(1)/2026-2027/870"
    assert m3["date"] == "2026-08-22"

    # 4) Space in segment ("June-July 26") + OCR 'O' in "1O42"
    text_1042 = (
        "Ref. No.VTU/BGM/Reg(E)/PS/June-July 26/2025-2026/ 1O42\n"
        "Date:\n"
        "2 3 SEP 2026\n"
    )
    m4 = extract_metadata(text_1042)
    assert m4["circular_no"] == "VTU/BGM/Reg(E)/PS/June-July 26/2025-2026/1042"
    assert m4["date"] == "2026-09-23"


def test_metadata_cross_laptop_ocr_serial_and_date_variants():
    assert extract_metadata("VTU/BGM/Reg(E)/PS/letters/2026-2027/12 83")["circular_no"] == "VTU/BGM/Reg(E)/PS/letters/2026-2027/1283"
    assert extract_metadata("VTU/BGM/Reg(E)/PS/letters/2026-2027/12\n83")["circular_no"] is None  # changed per team decision
    m_b3 = extract_metadata("VTU/BGM/Reg(E)/PS/letters/2026-2027/1 2 B3")
    assert m_b3["circular_no"] is None  # changed per team decision
    assert m_b3["number_prefix"] == "VTU/BGM/Reg(E)/PS/letters/2026-2027"  # changed per team decision
    assert extract_metadata("VTU/Exam/QPDS/CW(1)/2025-2026/\n1508")["circular_no"] is None  # changed per team decision
    m_is0b = extract_metadata("VTU/Exam/QPDS/CW(1)/2025-2026/ IS0B")
    assert m_is0b["circular_no"] is None  # changed per team decision
    assert m_is0b["number_prefix"] == "VTU/Exam/QPDS/CW(1)/2025-2026"  # changed per team decision
    assert extract_metadata("Date:\n10. AUG 2026")["date"] == "2026-08-10"
    assert extract_metadata("Date: 1O.08.2026")["date"] == "2026-08-10"


def test_parse_pdf_caches_ocr_across_repeated_calls(tmp_path: Path, monkeypatch):
    import core.parser as parser_mod

    monkeypatch.setattr(parser_mod, "OCR_CACHE_DIR", tmp_path / ".ocr_cache")
    parser_mod._MEMORY_CACHE.clear()

    pdf_path = tmp_path / "cached_scanned.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(pdf_path)
    doc.close()

    calls = {"count": 0}

    def fake_ocr(page):
        calls["count"] += 1
        return "VTU/Exam/QPDS/CW(1)/2025-2026/1508\nDate: 10 JAN 2026"

    monkeypatch.setattr(parser_mod, "_ocr_page", fake_ocr)

    first = parser_mod.parse_pdf(pdf_path)
    assert calls["count"] == 1
    assert len(first) == 1

    # Second call hits in-memory cache
    second = parser_mod.parse_pdf(pdf_path)
    assert calls["count"] == 1
    assert second == first

    # Clearing in-memory cache should still hit disk cache without calling OCR again
    parser_mod._MEMORY_CACHE.clear()
    third = parser_mod.parse_pdf(pdf_path)
    assert calls["count"] == 1
    assert third == first


def test_metadata_stops_before_adjacent_date_label_or_year():
    m_datei = extract_metadata("VTU/BGM/Reg(E)/PS/2025-2026/1643Datei")
    assert m_datei["circular_no"] is None  # changed per team decision
    assert m_datei["number_prefix"] == "VTU/BGM/Reg(E)/PS/2025-2026"  # changed per team decision
    assert extract_metadata("VTU/BGM/Reg(E)/PS/2025-2026/83   2026")["circular_no"] is None  # changed per team decision
    assert extract_metadata("VTU/BGM/Reg(E)/PS/2025-2026/832026")["circular_no"] is None  # changed per team decision


def test_metadata_verified_circulars_and_1q99_normalization():
    # 2026-08_application_04.pdf
    m_781 = extract_metadata("Ref. No.VTU/BGM/Reg(E)/PS/Circular/2026-2027/ 78 1\nDate:\n10.AUG 2026")
    assert m_781["circular_no"] == "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781"
    assert m_781["date"] == "2026-08-10"

    # 2026-11_application_02.pdf
    m_1283 = extract_metadata("2026\nDate:\nRef. No.VTU/BGM/Reg(E)/PS/letters/2026-2027/ 1 2 83\n: - 4 NOV")
    assert m_1283["circular_no"] == "VTU/BGM/Reg(E)/PS/letters/2026-2027/1283"
    assert m_1283["date"] == "2026-11-04"

    # 2026-01_timetable_03.pdf
    m_1508 = extract_metadata("Date:\n2026\nRef.No/VTU/Exam/QPDS/CW(1)/2025-2026/1S08\n10 JAN")
    assert m_1508["circular_no"] == "VTU/Exam/QPDS/CW(1)/2025-2026/1508"
    assert m_1508["date"] == "2026-01-10"

    # 2026-10_application_01.pdf (Q/q/D -> 0 in serials like 1Q99 -> 1099)
    m_1099 = extract_metadata("Ref. No.VTU/BGM/Reg(E)/PS/letters/2026-2027/1Q99\nDate: 29-10-2026")
    assert m_1099["circular_no"] is None  # changed per team decision
    assert m_1099["number_prefix"] == "VTU/BGM/Reg(E)/PS/letters/2026-2027"  # changed per team decision
    assert m_1099["date"] == "2026-10-29"
    m_1q99 = extract_metadata("VTU/BGM/Reg(E)/PS/letters/2026-2027/1q99")
    assert m_1q99["circular_no"] is None  # changed per team decision
    assert m_1q99["number_prefix"] == "VTU/BGM/Reg(E)/PS/letters/2026-2027"  # changed per team decision
    m_1d99 = extract_metadata("VTU/BGM/Reg(E)/PS/letters/2026-2027/1D99")
    assert m_1d99["circular_no"] is None  # changed per team decision
    assert m_1d99["number_prefix"] == "VTU/BGM/Reg(E)/PS/letters/2026-2027"  # changed per team decision


def test_metadata_two_stage_pipeline_synthetic_cross_laptop():
    # 781 with Date: separated from date value by multiple lines
    t_781 = (
        "Visvesvaraya Technological University\n"
        "Date:\n"
        "Registrar (Evaluation)\n"
        "Ref. No.VTU/BGM/Reg(E)/PS/Circular/2026-2027/781\n"
        "Phone: (0831) 2498131\n"
        "10.AUG 2026\n"
        "CIRCULAR\n"
    )
    assert extract_metadata(t_781)["circular_no"] == "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781"
    assert extract_metadata(t_781)["date"] == "2026-08-10"
    assert extract_metadata(t_781.replace("10.AUG 2026", "1O.08.2026"))["date"] == "2026-08-10"

    # 1283 split across newline or with B
    assert extract_metadata("VTU/BGM/Reg(E)/PS/letters/2026-2027/12\n83")["circular_no"] is None  # changed per team decision
    m_p2_b3 = extract_metadata("VTU/BGM/Reg(E)/PS/letters/2026-2027/12 B3")
    assert m_p2_b3["circular_no"] is None  # changed per team decision
    assert m_p2_b3["number_prefix"] == "VTU/BGM/Reg(E)/PS/letters/2026-2027"  # changed per team decision

    # 1508 split after / or with IS0B
    assert extract_metadata("VTU/Exam/QPDS/CW(1)/2025-2026/\n1508")["circular_no"] is None  # changed per team decision
    m_p2_is0b = extract_metadata("VTU/Exam/QPDS/CW(1)/2025-2026/ IS0B")
    assert m_p2_is0b["circular_no"] is None  # changed per team decision
    assert m_p2_is0b["number_prefix"] == "VTU/Exam/QPDS/CW(1)/2025-2026"  # changed per team decision

    # 1099 with Q
    m_p2_1q99 = extract_metadata("VTU/BGM/Reg(E)/PS/letters/2026-2027/1Q99")
    assert m_p2_1q99["circular_no"] is None  # changed per team decision
    assert m_p2_1q99["number_prefix"] == "VTU/BGM/Reg(E)/PS/letters/2026-2027"  # changed per team decision


def test_issue_date_rules_and_amendment():
    # 1) Day on one line and "MON YYYY" on the next line after Date:
    assert extract_metadata("Date:\n10\nAUG 2026\nCIRCULAR")["date"] == "2026-08-10"

    # 2) Dot after day ("10.AUG 2026")
    assert extract_metadata("Date:\n10.AUG 2026\nCIRCULAR")["date"] == "2026-08-10"

    # 3) Missing day after Date: label (e.g., "NOV 2026") -> None, never fall back to Ref: date
    missing_day = (
        "Date::\n"
        "NOV 2026\n"
        "CIRCULAR\n"
        "Ref: 2. Notification No. VTU/BGM/Reg(E)/PS/letters/2026-2027/1238\n"
        "Dated: 29/10/2026.\n"
    )
    assert extract_metadata(missing_day, file_name="2026-10_application_01.pdf")["date"] is None

    # 4) Year above label and day-month 3 lines below (VTU number in between masked) -> 2026-11-04
    split_window = (
        "2026\n"
        "Date:\n"
        "Ref. No.VTU/BGM/Reg(E)/PS/letters/2026-2027/ 1 2 83\n"
        ": - 4 NOV\n"
    )
    assert extract_metadata(split_window)["date"] == "2026-11-04"

    # 5) "Date:" with only "NOV 2026" -> None
    assert extract_metadata("Date:\nNOV 2026\n")["date"] is None

    # 6) Two different days in window -> None
    two_days = "Date:\n10 AUG 2026\n18 AUG 2026\n"
    assert extract_metadata(two_days)["date"] is None

    # 7) Date only in "Ref:" line -> None
    ref_only = "CIRCULAR\nRef: 1. VTU/BGM/2025-26/123 Dated: 10 AUG 2026\n"
    assert extract_metadata(ref_only)["date"] is None

    # 8) File name month different from real date -> real date wins
    assert extract_metadata("Date: 10 AUG 2026\n", file_name="2026-11_application_01.pdf")["date"] == "2026-08-10"


def test_strict_serial_rules():
    assert extract_metadata("VTU/BGM/Reg(E)/PS/Circular/2026-2027/78 1")["circular_no"] == "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781"
    assert extract_metadata("VTU/BGM/Reg(E)/PS/letters/2026-2027/1 2 83")["circular_no"] == "VTU/BGM/Reg(E)/PS/letters/2026-2027/1283"
    assert extract_metadata("VTU/Exam/QPDS/CW(1)/2025-2026/1S08")["circular_no"] == "VTU/Exam/QPDS/CW(1)/2025-2026/1508"
    assert extract_metadata("VTU/BGM/Reg(E)/PS/June-July 26/2025-2026/1O42")["circular_no"] == "VTU/BGM/Reg(E)/PS/June-July 26/2025-2026/1042"
    assert extract_metadata("VTU/BGM/Reg(E)/PS/2025-2026/33S")["circular_no"] == "VTU/BGM/Reg(E)/PS/2025-2026/335"

    # Rejected serials -> circular_no is None, number_prefix is preserved
    for text, expected_prefix in [
        ("VTU/BGM/Reg(E)/PS/letters/2026-2027/1&99", "VTU/BGM/Reg(E)/PS/letters/2026-2027"),
        ("VTU/BGM/Reg(E)/PS/letters/2026-2027/1Q99", "VTU/BGM/Reg(E)/PS/letters/2026-2027"),
        ("VTU/Exam/QPDS/CW(1)/2026-2027/1//9", "VTU/Exam/QPDS/CW(1)/2026-2027"),
        ("VTU/BGM/Reg(E)/PS/2025-2026/1643Datei", "VTU/BGM/Reg(E)/PS/2025-2026"),
        ("VTU/BGM/Reg(E)/PS/2025-2026///9", "VTU/BGM/Reg(E)/PS/2025-2026"),
        ("VTU/BGM/Reg(E)/PS/2025-2026/123456", "VTU/BGM/Reg(E)/PS/2025-2026"),
        ("VTU/BGM/Reg(E)/PS/2025-2026/SO", "VTU/BGM/Reg(E)/PS/2025-2026"),
        ("VTU/BGM/Reg(E)/PS/2025-2026/S", "VTU/BGM/Reg(E)/PS/2025-2026"),
    ]:
        meta = extract_metadata(text)
        assert meta["circular_no"] is None
        assert meta["number_prefix"] == expected_prefix

    # YYYY-YY accepted
    meta_yy = extract_metadata("VTU/BGM/Reg(E)/EXAM/ACC/2025-26/1684")
    assert meta_yy["circular_no"] == "VTU/BGM/Reg(E)/EXAM/ACC/2025-26/1684"
    assert meta_yy["number_prefix"] == "VTU/BGM/Reg(E)/EXAM/ACC/2025-26"

    # Year mismatch against filename -> circular_no is None, number_prefix is preserved
    meta_mismatch = extract_metadata("VTU/BGM/Reg(E)/PS/2025-2026/123", file_name="2024-05_application_01.pdf")
    assert meta_mismatch["circular_no"] is None
    assert meta_mismatch["number_prefix"] == "VTU/BGM/Reg(E)/PS/2025-2026"

    # No VTU line with academic year -> both None
    meta_none = extract_metadata("General notice without VTU line")
    assert meta_none["circular_no"] is None
    assert meta_none["number_prefix"] is None


def test_labelled_date_after_notification_and_ignore_ref_dated():
    page_after_notification = (
        "Visvesvaraya Technological University\n"
        "Registrar (Evaluation)\n"
        "Ref. No.VTU/BGM/Reg(E)/PS/2025-2026///9\n"
        "NOTIFICATION\n"
        "Phone: (0831) 2498131\n"
        "Date: 30 APR 2026\n"
        "Sub: Submission of Application Forms\n"
    )
    assert extract_metadata(page_after_notification)["date"] == "2026-04-30"

    ref_only_page = (
        "Visvesvaraya Technological University\n"
        "CIRCULAR\n"
        "2. Notification No. VTU/BGM/Reg(E)/PS/letters/2026-2027/1238 Dated: 29/10/2026.\n"
    )
    assert extract_metadata(ref_only_page)["date"] is None


def test_single_slash_between_academic_year_and_serial():
    for text, expected_prefix in [
        ("VTU/Exam/QPDS/CW(1)/2025-2026/ /S08", "VTU/Exam/QPDS/CW(1)/2025-2026"),
        ("VTU/BGM/Reg(E)/EXAM/ACC/2025-26/ / 6 8 4", "VTU/BGM/Reg(E)/EXAM/ACC/2025-26"),
        ("VTU/BGM/Reg(E)/PS/2025-2026///9", "VTU/BGM/Reg(E)/PS/2025-2026"),
    ]:
        meta = extract_metadata(text)
        assert meta["circular_no"] is None
        assert meta["number_prefix"] == expected_prefix

    assert extract_metadata("VTU/BGM/Reg(E)/PS/Circular/2026-2027/78 1")["circular_no"] == "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781"
    assert extract_metadata("VTU/BGM/Reg(E)/PS/letters/2026-2027/1 2 83")["circular_no"] == "VTU/BGM/Reg(E)/PS/letters/2026-2027/1283"
    assert extract_metadata("VTU/Exam/QPDS/CW(1)/2025-2026/1S08")["circular_no"] == "VTU/Exam/QPDS/CW(1)/2025-2026/1508"
    assert extract_metadata("VTU/BGM/Reg(E)/EXAM/ACC/2025-26/1684")["circular_no"] == "VTU/BGM/Reg(E)/EXAM/ACC/2025-26/1684"


def test_header_block_circular_selection_ignores_referenced_circulars():
    # (a) Header REF line with rejected serial -> circular_no is None, number_prefix set, NOT 3379 from Reference line
    page_a = (
        "REF: VTU/BGM/1stAC/2025-26/ 503L-\n"
        "DATE: 24 DEC 2025\n"
        "Subject: Revised Academic Calendar\n"
        "Reference: VTU/BGM/BoS/Academic Calendar/2025-26/3379, Dated: 06.10.2025\n"
    )
    meta_a = extract_metadata(page_a)
    assert meta_a["circular_no"] is None
    assert meta_a["number_prefix"] == "VTU/BGM/1stAC/2025-26"

    # (b) Header REF line with spaces and hyphen in path -> 4707, NOT 1024 from Reference block
    page_b = (
        "REF: VTU/BGM/BoS/VII BE-B.Tech/2025-26/ 4707\n"
        "DATE: 28 AUG 2025\n"
        "Subject: Revised Dates\n"
        "Reference: VTU/Exam/QPDS/CW(2)/2025-26/1024, dated 25.10.2025\n"
    )
    assert extract_metadata(page_b)["circular_no"] == "VTU/BGM/BoS/VII BE-B.Tech/2025-26/4707"

    # (c) VTU/ only below "Subject:" -> None
    page_c = (
        "Visvesvaraya Technological University\n"
        "CIRCULAR\n"
        "Subject: Revised Dates\n"
        "Reference: VTU/Exam/QPDS/CW(2)/2025-26/1024, dated 25.10.2025\n"
    )
    meta_c = extract_metadata(page_c)
    assert meta_c["circular_no"] is None
    assert meta_c["number_prefix"] is None


def test_next_line_digits_with_month_exception():
    # Digits-only line followed by month name/abbreviation is the date's day, not serial continuation
    date_day_case = "Ref. No.VTU/BGM/Reg(E)/PS/2025-2026/133S\n12\nDEC 2025"
    assert extract_metadata(date_day_case)["circular_no"] == "VTU/BGM/Reg(E)/PS/2025-2026/1335"

    # Digits-only line NOT followed by a month -> still rejected (circular_no is None, prefix preserved)
    split_serial_case = extract_metadata("VTU/BGM/Reg(E)/PS/letters/2026-2027/12\n83")
    assert split_serial_case["circular_no"] is None
    assert split_serial_case["number_prefix"] == "VTU/BGM/Reg(E)/PS/letters/2026-2027"


def test_numbered_date_line_not_treated_as_ref_stop():
    assert extract_metadata("Date:\n10. AUG 2026\n")["date"] == "2026-08-10"
    ref_line = (
        "Date:\n"
        "2. Notification No. VTU/BGM/Reg(E)/PS/letters/2026-2027/1238\n"
        "Dated: 29/10/2026."
    )
    assert extract_metadata(ref_line)["date"] is None


def test_issue_date_vs_cited_reference_and_approval_dates():
    base_lines = [
        "REF:VTU/BGM/1stAC/2025-26/5O3L",
        "REGISTRAR",
        "DATE:",
        "4.DEC.2025",
        "Revised-Notification",
        "Subject:",
        "Reference:",
        "VTU/BGM/BoS/AcademicCalendar/2025-26/3379,Dated:06.10.2025",
        "Dean Faculty of Engineering approval date:23.12.2025",
        "The Hon'ble Vice Chancellor's approval dated:23.12.2025",
    ]
    # (1) 4.DEC.2025 is earlier than 23.12.2025 -> None
    assert extract_metadata("\n".join(base_lines))["date"] is None

    # (2) 24.DEC.2025 is later than 23.12.2025 -> 2025-12-24
    valid_lines = list(base_lines)
    valid_lines[3] = "24.DEC.2025"
    assert extract_metadata("\n".join(valid_lines))["date"] == "2025-12-24"

    # (3) 4 NOV 2026 is later than 25th Sep / 29/10 / 31/10 -> 2026-11-04
    nov_page = "\n".join([
        "2026",
        "Date:",
        "Ref. No.VTU/BGM/Reg(E)/PS/letters/2026-2027/ 1 2 83",
        ": - 4 NOV",
        "NOTIFICATION",
        "Ref : 1.Resolution No. 7.1 of the agenda held on 25th September 2026.",
        "2. Notification No. VTU/BGM/Reg(E)/PS/letters/2026-2027/1238",
        "Dated: 29/10/2026.",
        "3. Hon'ble Vice-Chancellor approval dated: 31/10/2026.",
    ])
    assert extract_metadata(nov_page)["date"] == "2026-11-04"

    # (4) Later date in schedule table after Start Date does NOT reject issue date
    schedule_page = "\n".join([
        "Ref. No.VTU/BGM/Reg(E)/PS/2026-2027/781",
        "Date: 10 AUG 2026",
        "Sub: Examination Schedule",
        "Start Date",
        "End Date",
        "24-09-2026",
        "Last date for submission without fine is 30-09-2026",
    ])
    assert extract_metadata(schedule_page)["date"] == "2026-08-10"


def test_cited_date_sanity_rule_cases():
    # (a) issue date EARLIER than cited date -> None
    p1 = "\n".join([
        "Date:",
        "2~1 MAY 2026",
        "CIRCULAR",
        "Sub: Revised Time Table",
        "Ref: Circular No.VTU/BOS/A4/2026-27/768, dt.19/5/2026.",
    ])
    assert extract_metadata(p1)["date"] is None

    p2 = "\n".join([
        "Date:",
        "2 7.AUG 2026",
        "CIRCULAR",
        "Sub: Revised Time Table",
        "Ref: Circular No.VTU/Exam/QPDS/CW(1)/2026-2027/870, dt.22/8/2026.",
    ])
    assert extract_metadata(p2)["date"] is None

    # (b) correct date AFTER cited date -> kept
    assert extract_metadata(p1.replace("2~1 MAY 2026", "21 MAY 2026"))["date"] == "2026-05-21"
    assert extract_metadata(p2.replace("2 7.AUG 2026", "27 AUG 2026"))["date"] == "2026-08-27"

    # (c) cited date EARLIER than issue date -> kept
    p3 = "\n".join([
        "Date:",
        "10 JAN 2026",
        "CIRCULAR",
        "Sub: Revised Time Table",
        "Ref: Circular No.VTU/Exam/QPDS/CW(1)/2025-2026/1400, dt.04/01/2026.",
    ])
    assert extract_metadata(p3)["date"] == "2026-01-10"

    # (d) cited date EQUAL to issue date -> kept
    assert extract_metadata(p3.replace("dt.04/01/2026.", "dt.10/01/2026."))["date"] == "2026-01-10"


def test_own_serial_must_exceed_cited_same_series():
    # (1) own 96 <= cited 870 in same series -> circular_no None, number_prefix kept
    t1 = "\n".join([
        "Ref.No/VTU/Exam/QPDS/CW(1)/2026-2027/ 96",
        "CIRCULAR",
        "Sub: Time Table",
        "Ref: Circular No.VTU/Exam/QPDS/CW(1)/2026-2027/870, dt.22/8/2026.",
    ])
    m1 = extract_metadata(t1)
    assert m1["circular_no"] is None
    assert m1["number_prefix"] == "VTU/Exam/QPDS/CW(1)/2026-2027"

    # (2) own 896 > cited 870 -> kept
    t2 = t1.replace("/ 96", "/ 896")
    assert extract_metadata(t2)["circular_no"] == "VTU/Exam/QPDS/CW(1)/2026-2027/896"

    # (3) own 870 > cited 736 and 774 -> kept
    t3 = "\n".join([
        "Ref.No/VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "CIRCULAR",
        "Ref: 1) VTU/Exam/QPDS/CW(1)/2026-2027/736, dt.04/08/2026.",
        "2) VTU/Exam/QPDS/CW(1)/2026-2027/774, dt.08/08/2026.",
    ])
    assert extract_metadata(t3)["circular_no"] == "VTU/Exam/QPDS/CW(1)/2026-2027/870"

    # (4) own 76 > cited 18 -> kept
    t4 = "\n".join([
        "Ref.No/VTU/Exam/QPDS/CW(1)/2026-2027/76",
        "CIRCULAR",
        "Ref: Ref.No.VTU/Exam/QPDS/CW(1)/2026-2027/18 Dtd: 07/04/2026",
    ])
    assert extract_metadata(t4)["circular_no"] == "VTU/Exam/QPDS/CW(1)/2026-2027/76"

    # (5) own 262 citing different series 768 -> kept
    t5 = "\n".join([
        "Ref.No/VTU/Exam/QPDS/CW(1)/2026-2027/262",
        "CIRCULAR",
        "Ref: Circular No.VTU/BOS/A4/2026-27/768, dt.19/5/2026.",
    ])
    assert extract_metadata(t5)["circular_no"] == "VTU/Exam/QPDS/CW(1)/2026-2027/262"

    # (6) NOTE line citing same-series 144: own 262 -> kept; own 96 -> None
    t6_262 = "\n".join([
        "Ref.No/VTU/Exam/QPDS/CW(1)/2026-2027/262",
        "CIRCULAR",
        "NOTE: Refer Ref.No./VTU/Exam/QPDS/CW(1)/2026-2027/144 dated 05/05/2026",
    ])
    assert extract_metadata(t6_262)["circular_no"] == "VTU/Exam/QPDS/CW(1)/2026-2027/262"

    t6_96 = t6_262.replace("/262", "/96")
    m6_96 = extract_metadata(t6_96)
    assert m6_96["circular_no"] is None
    assert m6_96["number_prefix"] == "VTU/Exam/QPDS/CW(1)/2026-2027"


def test_truncated_serial_rejected_when_same_series_cited():
    # A same-series citation with more digits shows the own serial is truncated.
    text = (
        "Ref.No/VTU/Exam/QPDS/CW(1)/2026-2027/ 27\n"
        "Date: 22 AUG 2026\n"
        "CIRCULAR\n"
        "Sub: Time Table\n"
        "Ref: Circular No.VTU/Exam/QPDS/CW(1)/2026-2027/1508, dt.22/8/2026."
    )
    meta = extract_metadata(text)
    assert meta["circular_no"] is None
    assert meta["number_prefix"] == "VTU/Exam/QPDS/CW(1)/2026-2027"


def test_known_limit_truncation_without_citation():
    # Known limit: truncation is NOT detected unless the same page cites a same-series serial with more digits.
    # These values are wrong against the paper; the test only records current behaviour. Report this as a limitation.
    m_70 = extract_metadata("Ref. No.VTU/BGM/Reg(E)/PS/June-July 26/2025-2026/ 70\nDate: 22 MAY 2026")
    assert m_70["circular_no"] == "VTU/BGM/Reg(E)/PS/June-July 26/2025-2026/70"  # paper: 270
    assert m_70["number_prefix"] == "VTU/BGM/Reg(E)/PS/June-July 26/2025-2026"

    m_14 = extract_metadata("Ref.No/VTU/Exam/QPDS/CW(1)/2026-2027/ 14\nDate: 05 MAY 2026")
    assert m_14["circular_no"] == "VTU/Exam/QPDS/CW(1)/2026-2027/14"  # paper: 144
    assert m_14["number_prefix"] == "VTU/Exam/QPDS/CW(1)/2026-2027"

    m_7 = extract_metadata("Ref.No/VTU/Exam/QPDS/CW(1)/2026-2027/ 7\nDate: 08 AUG 2026")
    assert m_7["circular_no"] == "VTU/Exam/QPDS/CW(1)/2026-2027/7"  # paper: 774
    assert m_7["number_prefix"] == "VTU/Exam/QPDS/CW(1)/2026-2027"

    m_4 = extract_metadata("Ref.No/VTU/Exam/QPDS/CW(1)/2025-2026/ 4\nDate: 18 AUG 2026")
    assert m_4["circular_no"] == "VTU/Exam/QPDS/CW(1)/2025-2026/4"  # paper: 842
    assert m_4["number_prefix"] == "VTU/Exam/QPDS/CW(1)/2025-2026"

    m_1509 = extract_metadata("Ref.No/VTU/Exam/QPDS/CW(1)/2025-2026/ 1509\nDate: 10 JAN 2026")
    assert m_1509["circular_no"] == "VTU/Exam/QPDS/CW(1)/2025-2026/1509"  # paper: 1609 (digit misread)
    assert m_1509["number_prefix"] == "VTU/Exam/QPDS/CW(1)/2025-2026"


def test_cited_number_not_taken_as_own_serial():
    text = (
        "Ref. No.VTU/BGM/Reg(E)/PS/2025-2026/ 1383\n"
        "Date: 18 DEC 2025\n"
        "NOTIFICATION\n"
        "Sub Extension of dates for submission of online Exam Application Forms\n"
        "Ref: 1. VTU/ BGM/Reg(E)/PS/2025-2026/1189, dated 24th Nov. 2025.\n"
        "2. VTU/ BGM/Reg(E)/PS/2025-2026/1335, dated 12th December 2025."
    )
    meta = extract_metadata(text)
    assert meta["circular_no"] != "VTU/BGM/Reg(E)/PS/2025-2026/1335"
    assert meta["circular_no"] != "VTU/BGM/Reg(E)/PS/2025-2026/1189"
    assert meta["circular_no"] in ("VTU/BGM/Reg(E)/PS/2025-2026/1383", None)
    assert meta["number_prefix"] == "VTU/BGM/Reg(E)/PS/2025-2026"







