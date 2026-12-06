"""
Module: core/claim_extractor.py
Owner: P3 (LLM/claims/verifier)

Purpose:
Extract key claims from forwarded social media / WhatsApp VTU messages.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, Optional

from core.llm import chat_json

CLAIM_FIELDS = (
    "event",
    "exam",
    "new_date",
    "circular_no",
    "issuer",
    "notice_date",
)

_EMPTY_MARKERS = {
    "",
    "none",
    "null",
    "n/a",
    "na",
    "unknown",
    "missing",
    "not specified",
    "not mentioned",
    "not available",
}

_SYSTEM_PROMPT = """You extract structured facts from forwarded VTU notices.

Return ONLY a single JSON object with these exact keys:
{
  "event": string or null,
  "exam": string or null,
  "new_date": string or null,
  "circular_no": string or null,
  "issuer": string or null,
  "notice_date": string or null
}

Strict rules:
- Extract ONLY information explicitly stated in the notice text.
- NEVER guess, assume, or invent missing information. Use null when missing.
- "event": short description of the main action/subject (e.g., "postponement", "cancellation", "application", "timetable").
- "exam": specific exam/semester/course mentioned (e.g., "3rd sem", "7th Semester BE"), or null if not stated.
- "new_date": rescheduled/effective/deadline date in ISO format YYYY-MM-DD when a full date is explicitly stated for the event; otherwise null. Do not put the circular issue date here unless the event itself occurs on that date.
- "circular_no": exact circular or reference number printed in the message, or null if absent.
- "issuer": issuing authority explicitly named in the message (e.g., "VTU"), or null if absent.
- "notice_date": the issue/dated date printed on the forwarded notice itself in ISO format YYYY-MM-DD (e.g., "dated 10.08.2026" -> "2026-08-10"), or null if no notice date is printed.
"""

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y/%m/%d",
    "%Y.%m.%d",
    "%d.%m.%Y",
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%d %b %Y",
    "%d %B %Y",
    "%b %d %Y",
    "%B %d %Y",
)

_MONTH_PATTERN = (
    r"(?:January|February|March|April|May|June|July|August|"
    r"September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)"
)

_MESSAGE_DATE_RE = re.compile(
    rf"(?<!\d)\d{{4}}[-/.]\d{{1,2}}[-/.]\d{{1,2}}(?!\d)"
    rf"|(?<!\d)\d{{1,2}}[-/.]\d{{1,2}}[-/.]\d{{4}}(?!\d)"
    rf"|(?<!\d)\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH_PATTERN}\s*,?\s*\d{{4}}(?!\d)"
    rf"|\b{_MONTH_PATTERN}\s+\d{{1,2}}(?:st|nd|rd|th)?\s*,?\s*\d{{4}}(?!\d)",
    re.IGNORECASE,
)


def _empty_claim() -> Dict[str, Optional[str]]:
    """Return a claim dictionary with all expected keys set to None."""
    return {field: None for field in CLAIM_FIELDS}


def _clean_text(value: Any) -> Optional[str]:
    """Normalize LLM field values, mapping empty or placeholder values to None."""
    if value is None:
        return None
    text = str(value).strip()
    if text.lower() in _EMPTY_MARKERS:
        return None
    return text


def _normalize_iso_date(value: Any) -> Optional[str]:
    """Convert common explicit date strings into YYYY-MM-DD, or return None."""
    text = _clean_text(value)
    if text is None:
        return None

    iso_match = re.match(r"^(\d{4})-(\d{2})-(\d{2})(?:[T\s].*)?$", text)
    if iso_match:
        try:
            dt = datetime(
                int(iso_match.group(1)),
                int(iso_match.group(2)),
                int(iso_match.group(3)),
            )
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            return None

    # Strip ordinal suffixes like 1st, 2nd, 3rd, 12th, commas, and Sept -> Sep.
    normalized = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", text, flags=re.IGNORECASE)
    normalized = re.sub(r"\bsept\b", "Sep", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r",", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()

    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(normalized, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def _extract_dates_in_message(message: str) -> set[str]:
    """Return the set of normalized ISO dates explicitly present in message."""
    found: set[str] = set()
    for match in _MESSAGE_DATE_RE.finditer(message):
        iso_date = _normalize_iso_date(match.group(0))
        if iso_date is not None:
            found.add(iso_date)
    return found


def _is_present_in_message(value: str, message: str) -> bool:
    """Check whether a non-empty string appears in message ignoring whitespace."""
    compact_val = re.sub(r"\s+", "", value).lower()
    compact_msg = re.sub(r"\s+", "", message).lower()
    return bool(compact_val) and compact_val in compact_msg


def extract_claim(message: str) -> Dict[str, Optional[str]]:
    """
    Extract structured claims from forwarded message text using Ollama.

    Args:
        message: Forwarded notice text.

    Returns:
        dict: {
            "event": str | None,
            "exam": str | None,
            "new_date": str | None,
            "circular_no": str | None,
            "issuer": str | None,
            "notice_date": str | None,
        }
    """
    if not isinstance(message, str) or not message.strip():
        return _empty_claim()

    prompt = f"Forwarded notice:\n{message.strip()}"
    raw_result = chat_json(prompt=prompt, system_prompt=_SYSTEM_PROMPT)

    claim = _empty_claim()
    claim["event"] = _clean_text(raw_result.get("event"))
    claim["exam"] = _clean_text(raw_result.get("exam"))
    claim["issuer"] = _clean_text(raw_result.get("issuer"))

    circular_no = _clean_text(raw_result.get("circular_no"))
    if circular_no and _is_present_in_message(circular_no, message):
        claim["circular_no"] = circular_no

    claim["new_date"] = _normalize_iso_date(raw_result.get("new_date"))

    notice_date = _normalize_iso_date(raw_result.get("notice_date"))
    if notice_date is not None and notice_date in _extract_dates_in_message(message):
        claim["notice_date"] = notice_date

    return claim
