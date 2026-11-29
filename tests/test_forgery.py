"""
Tests for core/forgery_rules.py
"""
import pytest
from core.forgery_rules import check_forgery, normalize_number

VERIFIED_GROUND_TRUTH = [
    ("VTU/BGM/Reg(E)/PS/Circular/2026-2027/781", "2026-08-10"),
    ("VTU/BGM/Reg(E)/PS/letters/2026-2027/1283", "2026-11-04"),
    ("VTU/BGM/Reg(E)/PS/June-July 26/2025-2026/1042", "2026-09-23"),
    ("VTU/Exam/QPDS/CW(1)/2025-2026/1508", "2026-01-10"),
    ("VTU/Exam/QPDS/CW(1)/2026-2027/870", "2026-08-22"),
]


@pytest.mark.parametrize("circ_no, notice_date", VERIFIED_GROUND_TRUTH)
def test_verified_circulars_give_no_flags(circ_no, notice_date):
    """5 verified ground truth pairs must give NO flags when known_numbers contains them."""
    claim = {
        "circular_no": circ_no,
        "notice_date": notice_date,
        "new_date": "2026-09-15",
    }
    known = [circ_no]
    flags = check_forgery(claim, known_numbers=known)
    assert flags == [], f"Expected 0 flags for {circ_no}, got: {flags}"


def test_spaces_around_slashes_still_match():
    """Spaces around slashes should be normalized and still match known numbers."""
    claim = {
        "circular_no": "VTU / BGM / Reg(E) / PS / Circular / 2026-2027 / 781",
        "notice_date": "2026-08-10",
    }
    known = {"VTU/BGM/Reg(E)/PS/Circular/2026-2027/781"}
    flags = check_forgery(claim, known_numbers=known)
    assert flags == []


def test_non_consecutive_academic_year_gives_hard_flag():
    """Academic year 2025-2027 is non-consecutive and must yield a HARD flag."""
    claim = {
        "circular_no": "VTU/BGM/Reg(E)/PS/2025-2027/100",
        "notice_date": "2026-01-15",
    }
    flags = check_forgery(claim)
    hard_flags = [f for f in flags if f.get("severity") == "hard"]
    assert any(f.get("rule") == "academic_year" for f in hard_flags)


def test_number_vs_date_mismatch_gives_only_soft_flags():
    """Number with 2022-2023 and notice_date 2026-11-04 gives only SOFT flags."""
    num = "VTU/BGM/Reg(E)/PS/2022-2023/500"
    claim = {
        "circular_no": num,
        "notice_date": "2026-11-04",
    }
    flags = check_forgery(claim, known_numbers=[num])
    assert len(flags) > 0
    assert all(f.get("severity") == "soft" for f in flags)
    assert any(f.get("rule") == "number_vs_date" for f in flags)


def test_unfamiliar_format_gives_only_soft_flags():
    """ABC-123 does not start with VTU/ and has fewer than 3 parts; gives only SOFT flags."""
    claim = {
        "circular_no": "ABC-123",
        "notice_date": "2026-05-10",
    }
    flags = check_forgery(claim, known_numbers=["ABC-123"])
    assert len(flags) > 0
    assert all(f.get("severity") == "soft" for f in flags)
    assert any(f.get("rule") == "number_format" for f in flags)


def test_valid_number_missing_from_known_gives_only_number_not_indexed():
    """A valid circular number missing from known_numbers gives only number_not_indexed (SOFT)."""
    claim = {
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "notice_date": "2026-08-10",
    }
    known = {"VTU/Exam/QPDS/CW(1)/2025-2026/1508"}  # Different circular
    flags = check_forgery(claim, known_numbers=known)
    assert len(flags) == 1
    assert flags[0]["rule"] == "number_not_indexed"
    assert flags[0]["severity"] == "soft"


def test_empty_claim_gives_no_flags():
    """Empty claim or claim with missing optional fields gives NO flags."""
    assert check_forgery({}) == []
    assert check_forgery({"circular_no": None, "new_date": None, "notice_date": None}) == []
    assert check_forgery({"circular_no": "", "new_date": ""}) == []


def test_implausible_date_gives_hard_flag():
    """new_date 1980-01-01 gives a HARD date_implausible flag."""
    claim = {
        "new_date": "1980-01-01",
    }
    flags = check_forgery(claim)
    hard_flags = [f for f in flags if f.get("severity") == "hard"]
    assert any(f.get("rule") == "date_implausible" for f in hard_flags)
