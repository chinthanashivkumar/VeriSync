"""
Tests for core/pipeline.py using monkeypatch to isolate pipeline stages.
"""
import pytest
from core import pipeline


def test_pipeline_supports_no_flags_gives_verified(monkeypatch):
    """Evidence supports claim and no flags present -> verdict Verified."""
    monkeypatch.setattr(
        pipeline,
        "extract_claim",
        lambda msg: {"circular_no": None, "new_date": "2026-12-15", "event": "exam"},
    )
    monkeypatch.setattr(
        pipeline,
        "search",
        lambda q: [{"text": "Official timetable notice", "score": 0.95}],
    )
    monkeypatch.setattr(
        pipeline,
        "verify",
        lambda claim, hits: {"result": "supports", "clause": "Official clause text"},
    )

    res = pipeline.verify_notice("Sample forwarded notice")
    assert res["verdict"] == "Verified"
    assert "error" not in res
    assert res["evidence"]["result"] == "supports"


def test_pipeline_contradicts_gives_contradicted(monkeypatch):
    """Evidence contradicts claim -> verdict Contradicted."""
    monkeypatch.setattr(
        pipeline,
        "extract_claim",
        lambda msg: {"circular_no": None, "new_date": "2026-12-15", "event": "exam"},
    )
    monkeypatch.setattr(
        pipeline,
        "search",
        lambda q: [{"text": "Official timetable notice", "score": 0.9}],
    )
    monkeypatch.setattr(
        pipeline,
        "verify",
        lambda claim, hits: {"result": "contradicts", "clause": "Exams are not postponed"},
    )

    res = pipeline.verify_notice("Sample forwarded notice")
    assert res["verdict"] == "Contradicted"
    assert "error" not in res


def test_pipeline_not_found_gives_unverified(monkeypatch):
    """Evidence not found -> verdict Unverified."""
    monkeypatch.setattr(
        pipeline,
        "extract_claim",
        lambda msg: {"circular_no": None, "new_date": "2026-12-15", "event": "exam"},
    )
    monkeypatch.setattr(pipeline, "search", lambda q: [])
    monkeypatch.setattr(
        pipeline,
        "verify",
        lambda claim, hits: {"result": "not_found", "clause": None},
    )

    res = pipeline.verify_notice("Sample forwarded notice")
    assert res["verdict"] == "Unverified"
    assert "error" not in res


def test_pipeline_supports_plus_hard_flag_gives_unverified(monkeypatch):
    """Evidence supports claim but check_forgery produces a HARD flag -> verdict Unverified."""
    # Academic year 2025-2027 triggers a HARD flag
    monkeypatch.setattr(
        pipeline,
        "extract_claim",
        lambda msg: {
            "circular_no": "VTU/BGM/Reg(E)/PS/2025-2027/100",
            "new_date": None,
        },
    )
    monkeypatch.setattr(
        pipeline,
        "search",
        lambda q: [{"text": "Official circular excerpt", "score": 0.9}],
    )
    monkeypatch.setattr(
        pipeline,
        "verify",
        lambda claim, hits: {"result": "supports", "clause": "Matching text"},
    )

    res = pipeline.verify_notice("Sample forwarded notice with invalid circular")
    assert res["verdict"] == "Unverified"
    hard_flags = [f for f in res.get("flags", []) if f.get("severity") == "hard"]
    assert len(hard_flags) > 0


def test_pipeline_stage_raises_gives_unverified_with_error(monkeypatch):
    """If a stage raises an exception, return verdict Unverified with an 'error' key and no crash."""
    def broken_search(query):
        raise RuntimeError("Vector database connection timed out")

    monkeypatch.setattr(
        pipeline,
        "extract_claim",
        lambda msg: {"circular_no": None, "new_date": "2026-12-15", "event": "exam"},
    )
    monkeypatch.setattr(pipeline, "search", broken_search)

    res = pipeline.verify_notice("Any notice message")
    assert res["verdict"] == "Unverified"
    assert "error" in res
    assert "search" in res["error"].lower()
    assert "timed out" in res["error"].lower()


def test_pipeline_stage_invalid_shape_gives_unverified_with_error(monkeypatch):
    """If a stage returns an unexpected data type, return verdict Unverified with an 'error' key."""
    monkeypatch.setattr(
        pipeline,
        "extract_claim",
        lambda msg: "this is not a dictionary",
    )

    res = pipeline.verify_notice("Any notice message")
    assert res["verdict"] == "Unverified"
    assert "error" in res
    assert "extract_claim" in res["error"]


def test_known_numbers_ignores_rows_not_hand_verified(tmp_path, monkeypatch):
    """known_numbers() keeps only rows where source == 'hand_verified'."""
    temp_csv = tmp_path / "tracking_sheet.csv"
    temp_csv.write_text(
        "file name,circular number,issue date,source\n"
        "sample_verified.pdf,VTU/Exam/QPDS/CW(1)/2026-2027/870,2026-08-22,hand_verified\n"
        "sample_parser.pdf,VTU/BGM/Reg(E)/PS/Circular/2026-2027/7,2026-08-10,parser\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(pipeline, "_TRACKING_SHEET_PATH", temp_csv)
    pipeline.known_numbers.cache_clear()
    try:
        nums = pipeline.known_numbers()
    finally:
        pipeline.known_numbers.cache_clear()

    assert nums == {"vtu/exam/qpds/cw(1)/2026-2027/870"}
    assert "vtu/bgm/reg(e)/ps/circular/2026-2027/7" not in nums


def test_empty_claim_is_unverified_even_if_verifier_supports(monkeypatch):
    """Empty claim (only issuer set) must return Unverified with reason 'no_claim_fields'."""
    monkeypatch.setattr(
        pipeline,
        "extract_claim",
        lambda msg: {
            "event": None,
            "circular_no": None,
            "new_date": None,
            "issuer": "Anna University",
        },
    )
    monkeypatch.setattr(
        pipeline,
        "search",
        lambda q: [{"text": "Some circular text", "score": 0.9}],
    )
    monkeypatch.setattr(
        pipeline,
        "verify",
        lambda claim, hits: {"result": "supports", "clause": "Some clause"},
    )

    res = pipeline.verify_notice("Anna University notice without claim fields")
    assert res["verdict"] == "Unverified"
    assert res.get("reason") == "no_claim_fields"


def test_empty_claim_skips_search_and_verify(monkeypatch):
    """Empty claim must short-circuit before calling search or verify."""
    search_called = False
    verify_called = False

    def fake_search(q):
        nonlocal search_called
        search_called = True
        return [{"text": "Some circular text", "score": 0.9}]

    def fake_verify(claim, hits):
        nonlocal verify_called
        verify_called = True
        return {"result": "supports", "clause": "Some clause"}

    monkeypatch.setattr(
        pipeline,
        "extract_claim",
        lambda msg: {
            "event": None,
            "circular_no": None,
            "new_date": None,
            "issuer": "Anna University",
        },
    )
    monkeypatch.setattr(pipeline, "search", fake_search)
    monkeypatch.setattr(pipeline, "verify", fake_verify)

    res = pipeline.verify_notice("Anna University notice without claim fields")
    assert res["verdict"] == "Unverified"
    assert res.get("reason") == "no_claim_fields"
    assert search_called is False
    assert verify_called is False


def test_event_only_claim_is_unverified(monkeypatch):
    """Event-only claim (no circular_no or new_date) returns Unverified / insufficient_claim and skips search & verify."""
    search_called = False
    verify_called = False

    def fake_search(q):
        nonlocal search_called
        search_called = True
        return [{"text": "Some circular text", "score": 0.9}]

    def fake_verify(claim, hits):
        nonlocal verify_called
        verify_called = True
        return {"result": "supports", "clause": "Some clause"}

    monkeypatch.setattr(
        pipeline,
        "extract_claim",
        lambda msg: {
            "event": "application",
            "circular_no": None,
            "new_date": None,
            "issuer": None,
        },
    )
    monkeypatch.setattr(pipeline, "search", fake_search)
    monkeypatch.setattr(pipeline, "verify", fake_verify)

    res = pipeline.verify_notice("Application notice without number or date")
    assert res["verdict"] == "Unverified"
    assert res.get("reason") == "insufficient_claim"
    assert search_called is False
    assert verify_called is False


def test_made_up_anna_notice_is_unverified(monkeypatch):
    """Made-up Anna University notice with only event='application' must return Unverified even if verifier supports."""
    monkeypatch.setattr(
        pipeline,
        "extract_claim",
        lambda msg: {
            "event": "application",
            "circular_no": None,
            "new_date": None,
            "issuer": None,
        },
    )
    monkeypatch.setattr(
        pipeline,
        "search",
        lambda q: [{"text": "Official VTU application circular", "score": 0.9}],
    )
    monkeypatch.setattr(
        pipeline,
        "verify",
        lambda claim, hits: {"result": "supports", "clause": "Official clause"},
    )

    res = pipeline.verify_notice(
        "Anna University announces semester tuition fee refund applications through the student finance portal."
    )
    assert res["verdict"] == "Unverified"


def test_claim_with_number_still_follows_normal_flow(monkeypatch):
    """Claim with circular_no and new_date proceeds normally to search, verify, and decide."""
    monkeypatch.setattr(
        pipeline,
        "extract_claim",
        lambda msg: {
            "event": "postponement",
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "new_date": "2026-12-15",
        },
    )
    monkeypatch.setattr(
        pipeline,
        "search",
        lambda q: [{"text": "Official postponement circular", "score": 0.95}],
    )
    monkeypatch.setattr(
        pipeline,
        "verify",
        lambda claim, hits: {"result": "supports", "clause": "Exams postponed"},
    )

    res = pipeline.verify_notice(
        "VTU/Exam/QPDS/CW(1)/2026-2027/870 exams postponed to 2026-12-15"
    )
    assert res["verdict"] == "Verified"
