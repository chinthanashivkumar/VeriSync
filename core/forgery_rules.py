"""
Module: core/forgery_rules.py
Owner: P4 (forgery/verdict/app/repo)

Purpose:
Rule-based heuristic checks for forwarded VTU notices to detect forgery,
invalid circular numbering, and anomalous dates.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Collection, Dict, List, Optional


def normalize_number(raw: Optional[str]) -> str:
    """
    Normalize circular number:
    - remove spaces around '/'
    - collapse multiple spaces to a single space, strip edges
    - convert to lowercase
    """
    if raw is None:
        return ""
    text = str(raw).strip()
    if not text:
        return ""
    text = re.sub(r"\s*/\s*", "/", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.lower()


def _parse_iso_date(date_str: Any) -> Optional[datetime]:
    """Parse an ISO date string (YYYY-MM-DD or ISO datetime) or return None."""
    if not date_str or not isinstance(date_str, str):
        return None
    val = date_str.strip()
    try:
        return datetime.fromisoformat(val)
    except ValueError:
        m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", val)
        if m:
            try:
                return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            except ValueError:
                return None
    return None


def check_forgery(
    claim: Dict[str, Any], known_numbers: Optional[Collection[str]] = None
) -> List[Dict[str, str]]:
    """
    Check extracted claim for common indicators of forgery.

    Rules:
    - normalize_number(): remove spaces around "/", collapse spaces, lower case.
    - If claim["circular_no"] is present:
      * If it does not start with "vtu/" or has fewer than 3 slash-separated parts:
        add SOFT flag "number_format".
      * Otherwise look for an academic year (regex (?<!\\d)(20\\d{2})\\s*-\\s*(20\\d{2})(?!\\d)):
        - If two years are not consecutive: add HARD flag "academic_year".
        - If they are consecutive and claim.get("notice_date") is an ISO date whose year
          is outside [start_year - 1, end_year + 1]: add SOFT flag "number_vs_date".
      * If known_numbers is not None and normalized number is not in the normalized set:
        add SOFT flag "number_not_indexed".
    - If claim["new_date"] parses as an ISO date with year < 2000 or > this year + 2:
      add HARD flag "date_implausible".
    - An unreadable date gives NO flag.
    - A missing number gives NO flag.

    Args:
        claim: Dict with keys event, exam, new_date, circular_no, issuer, notice_date.
        known_numbers: Optional collection of known/indexed circular numbers.

    Returns:
        List of dicts: {"rule": str, "severity": "hard" | "soft", "detail": str}
    """
    flags: List[Dict[str, str]] = []
    circular_no = claim.get("circular_no")
    new_date = claim.get("new_date")
    notice_date = claim.get("notice_date")

    # 1. Circular number checks
    if circular_no is not None and str(circular_no).strip():
        raw_circ = str(circular_no).strip()
        norm_circ = normalize_number(raw_circ)
        parts = norm_circ.split("/")

        if not norm_circ.startswith("vtu/") or len(parts) < 3:
            flags.append(
                {
                    "rule": "number_format",
                    "severity": "soft",
                    "detail": f"Circular number '{raw_circ}' does not follow standard VTU format (must start with VTU/ and have >= 3 parts).",
                }
            )
        else:
            # Look for academic year e.g. 2025-2026
            m = re.search(r"(?<!\d)(20\d{2})\s*-\s*(20\d{2})(?!\d)", raw_circ)
            if m:
                start_year = int(m.group(1))
                end_year = int(m.group(2))
                if end_year != start_year + 1:
                    flags.append(
                        {
                            "rule": "academic_year",
                            "severity": "hard",
                            "detail": f"Academic year '{start_year}-{end_year}' in circular number '{raw_circ}' is not consecutive.",
                        }
                    )
                else:
                    if notice_date:
                        ndt = _parse_iso_date(str(notice_date))
                        if ndt:
                            if ndt.year < (start_year - 1) or ndt.year > (end_year + 1):
                                flags.append(
                                    {
                                        "rule": "number_vs_date",
                                        "severity": "soft",
                                        "detail": f"Notice date year {ndt.year} is inconsistent with circular academic year {start_year}-{end_year}.",
                                    }
                                )

        # Known numbers check
        if known_numbers is not None:
            norm_known = {normalize_number(k) for k in known_numbers if k}
            if norm_circ not in norm_known:
                flags.append(
                    {
                        "rule": "number_not_indexed",
                        "severity": "soft",
                        "detail": f"Circular number '{raw_circ}' is not in known indexed circulars.",
                    }
                )

    # 2. Date implausibility check
    if new_date:
        dt = _parse_iso_date(str(new_date))
        if dt:
            current_year = datetime.now().year
            if dt.year < 2000 or dt.year > (current_year + 2):
                flags.append(
                    {
                        "rule": "date_implausible",
                        "severity": "hard",
                        "detail": f"Date '{new_date}' year {dt.year} is outside plausible range (2000 - {current_year + 2}).",
                    }
                )

    return flags
