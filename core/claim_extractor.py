"""
Module: core/claim_extractor.py
Owner: P3 (LLM/claims/verifier)

Purpose:
Extract key claims from forwarded social media / WhatsApp VTU messages.
Uses deterministic extraction first for structured identifiers, dates, and
standard notices, falling back to Ollama only when messages are ambiguous.
"""
from __future__ import annotations

import logging
import re
import time
from datetime import datetime
from typing import Optional, TypedDict

from core.llm import chat_json

logger = logging.getLogger(__name__)

CLAIM_FIELDS = (
    "event",
    "exam",
    "new_date",
    "circular_no",
    "issuer",
    "notice_date",
    "is_negated",
)


class ExtractedClaim(TypedDict):
    """Structured claim dictionary returned by extract_claim()."""

    event: Optional[str]
    exam: Optional[str]
    new_date: Optional[str]
    circular_no: Optional[str]
    issuer: Optional[str]
    notice_date: Optional[str]
    is_negated: bool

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

_GENERIC_EXAM_WORDS = {
    "exam",
    "exams",
    "examination",
    "examinations",
    "test",
    "tests",
    "scheduled",
}

_SYSTEM_PROMPT = """Extract explicit facts from a forwarded VTU notice as one JSON object with keys:
"event", "exam", "new_date", "circular_no", "issuer", "notice_date".
Rules:
- Use ONLY facts explicitly in the text; use null when missing. Never guess.
- If the message denies, negates, or debunks a rumour (e.g. "NOT postponed", "not cancelled", "no postponement", "never rescheduled", "rumours ... are false"), NEVER set "event" to "postponement", "cancellation", or "reschedule"; use null or a negated phrase like "no postponement" / "not cancelled", and do NOT invent a date.
- "circular_no": preserve the full identifier verbatim (including slashes, brackets, parentheses, and year, e.g. "VTU/Exam/QPDS/CW(1)/2026-2027/870").
- "exam": explicit semester/course/exam name (e.g. "3rd sem", "1st/2nd sem", "5th semester BE"), or null if absent. NEVER put a circular number, reference ID, or date in "exam".
- "new_date": revised/postponed/effective date in YYYY-MM-DD, or null.
- "notice_date": explicit issue date only (e.g. "Notice dated", "Circular dated", "Issued on", "Date of issue", "Dated:") in YYYY-MM-DD, or null. NEVER use postponed, scheduled, or exam dates as notice_date.
- "event": short action/topic (e.g. "postponement", "cancellation", "timetable", "application"), or null if negated/unclear.
- "issuer": explicitly named authority (e.g. "VTU"), or null."""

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

_DATE_TOKEN_PATTERN = (
    rf"(?:(?<!\d)\d{{4}}[-/.]\d{{1,2}}[-/.]\d{{1,2}}(?!\d)"
    rf"|(?<!\d)\d{{1,2}}[-/.]\d{{1,2}}[-/.]\d{{4}}(?!\d)"
    rf"|(?<!\d)\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH_PATTERN}\s*,?\s*\d{{4}}(?!\d)"
    rf"|\b{_MONTH_PATTERN}\s+\d{{1,2}}(?:st|nd|rd|th)?\s*,?\s*\d{{4}}(?!\d))"
)

_MESSAGE_DATE_RE = re.compile(_DATE_TOKEN_PATTERN, re.IGNORECASE)

_VTU_CIRCULAR_RE = re.compile(
    r"\bVTU(?:\s*/\s*[A-Za-z0-9()_.\[\]-]+(?:\s+\d{2})?){1,8}"
    r"(?:\s*/\s*[A-Za-z0-9()_.\[\]-]+)",
    re.IGNORECASE,
)

_LABELED_CIRCULAR_RE = re.compile(
    r"\b(?:Circular|Ref\.?)\s*(?:"
    r"No\.?\s*[:\-]?\s*([A-Za-z0-9()_.\[\]-]+(?:/[A-Za-z0-9()_.\[\]-]+)+|"
    r"[A-Za-z0-9()_.\[\]-]+-\d+[A-Za-z0-9()_.\[\]/]*)"
    r"|[:\-]?\s*([A-Za-z0-9()_.\[\]-]+(?:/[A-Za-z0-9()_.\[\]-]+)*-\d+[A-Za-z0-9()_.\[\]/]*|"
    r"[A-Za-z0-9()_.\[\]-]+(?:/[A-Za-z0-9()_.\[\]-]+){2,})"
    r")",
    re.IGNORECASE,
)

_NOTICE_DATE_PATTERNS = (
    re.compile(
        rf"\b(?:Notice|Circular|Notification|Letter|Memo)\b[^\n]{{0,80}}?"
        rf"\b(?:dated|dt\.?)\s*[:\-]?\s*({_DATE_TOKEN_PATTERN})",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:Notice|Circular|Notification|Letter|Memo)\s+date\s*[:\-]\s*({_DATE_TOKEN_PATTERN})",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:Issued\s+(?:on|dated|dt\.?)|Date\s+of\s+issue|Issue\s+date)"
        rf"\s*[:\-]?\s*({_DATE_TOKEN_PATTERN})",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bRef\.?\s*(?:No\.?)?\s*[^\n,;]{{1,80}}?\s+"
        rf"(?:dated|dt\.?)\s*[:\-]?\s*({_DATE_TOKEN_PATTERN})",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?:^|[\n,;.|])\s*(?:Dated|Dt\.?)\s*[:\-]?\s*({_DATE_TOKEN_PATTERN})",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?:^|[\n,;])\s*Date\s*[:\-]\s*({_DATE_TOKEN_PATTERN})",
        re.IGNORECASE,
    ),
)

_NON_ISSUE_DATE_PREFIX_RE = re.compile(
    r"(?:\b(?:postpon(?:ed|ement|ing)|reschedul(?:ed|e|ing)|prepon(?:ed|ement)|"
    r"defer(?:red|ral)|shift(?:ed|ing)|extended|moved|"
    r"(?:originally\s+|earlier\s+|previously\s+)?scheduled|will\s+be\s+held|"
    r"commencing|effective|last\s+date|exam(?:ination)?\s+date)"
    r"(?:\s+(?:to|till|until|on|for|from|is))*\s+"
    r"(?:(?:next\s+)?(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\s+)?$"
    r"|\bfrom\s+$)",
    re.IGNORECASE,
)

_NEW_DATE_RE = re.compile(
    rf"\b(?:postponed|rescheduled|preponed|deferred|shifted|extended|"
    rf"revised(?:\s+examination)?\s+date(?:\s+is)?|will\s+be\s+held\s+on|"
    rf"commencing\s+(?:from|on)|last\s+date(?:\s+[^.\n]{{0,40}})?\s+is)"
    rf"\s+(?:to|till|until|on|from)?\s*({_DATE_TOKEN_PATTERN})",
    re.IGNORECASE,
)

_OLD_DATE_RE = re.compile(
    rf"\b(?:originally\s+|earlier\s+|previously\s+)?scheduled\s+"
    rf"(?:for|on|from)\s*({_DATE_TOKEN_PATTERN})",
    re.IGNORECASE,
)

_EVENT_KEYWORDS = (
    (re.compile(r"\bpostpon(?:ed|ement|ing)\b", re.IGNORECASE), "postponement"),
    (re.compile(r"\bcancell?(?:ed|ation|ing)\b", re.IGNORECASE), "cancellation"),
    (re.compile(r"\breschedul(?:ed|e|ing)\b", re.IGNORECASE), "reschedule"),
    (re.compile(r"\bauto[\s-]*promot(?:ed|ion)\b", re.IGNORECASE), "auto-promotion"),
    (re.compile(r"\brevaluation\b", re.IGNORECASE), "revaluation"),
    (re.compile(r"\btimetable\b|\btime\s+table\b", re.IGNORECASE), "timetable"),
    (re.compile(r"\bapplication(?:\s+forms?)?\b", re.IGNORECASE), "application"),
)

_POSITIVE_EVENTS = {
    "postponement",
    "cancellation",
    "reschedule",
    "auto-promotion",
}

_REF_NO_LABEL_RE = re.compile(
    r"\b(?:Circular|Ref\.?|Reference|Letter|Notice|Notification)\s+No\.?\b"
    r"|\bNo\.\s*(?=[A-Z0-9])",
    re.IGNORECASE,
)

_NEGATION_OR_RUMOUR_RE = re.compile(
    r"\b(?:"
    r"(?:not|never|neither|nor|no)\s+(?:\w+\s+){0,4}"
    r"(?:postpon(?:ed|ement|ing)|cancell?(?:ed|ation|ing)|reschedul(?:ed|e|ing)|"
    r"prepon(?:ed|ement)|defer(?:red|ral)|shift(?:ed|ing)|auto[\s-]*promot(?:ed|ion)|"
    r"announc(?:ed|ement)|chang(?:ed|es|e)|held\s+earlier|moved)"
    r"|(?:are|is|was|were|have|has|had|will|shall|would|should|could|do|does|did)\s+(?:not|never)\b"
    r"|(?:is|are|was|were)\s+(?:incorrect|wrong|not\s+true)\b"
    r"|without\s+(?:any\s+)?(?:postponement|cancellation|rescheduling|change)"
    r"|remain(?:s)?\s+unchanged|as\s+scheduled|as\s+per\s+schedule"
    r"|rumou?rs?|fake|hoax|false|baseless|untrue|misleading|fabricated|clarification|ignore\s+forwarded"
    r")\b",
    re.IGNORECASE,
)

_ORDINAL_SEM = r"(?:1st|2nd|3rd|[4-8]th|I{1,3}|IV|VI{0,3})"
_COMPOUND_SEM_BODY = (
    rf"{_ORDINAL_SEM}(?:\s*(?:/|&|,|\band\b|\bto\b)\s*{_ORDINAL_SEM})*"
    rf"\s*sem(?:ester)?"
    rf"(?:\s+(?:B\.?E\.?|B\.?Tech|BTech|B\.?Arch|M\.?Tech|MTech|MBA|MCA))?"
)
_COMPOUND_SEM_FULL_RE = re.compile(rf"^{_COMPOUND_SEM_BODY}$", re.IGNORECASE)

_EXAM_PATTERNS = (
    re.compile(rf"\b({_COMPOUND_SEM_BODY})\b", re.IGNORECASE),
    re.compile(
        r"\b(all\s+(?:engineering\s+)?semester(?:\s+examinations?)?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b((?:B\.?E\.?(?:\s*/\s*B\.?Tech)?|B\.?Tech|BTech|B\.?Arch|M\.?Tech|MTech|MBA|MCA)"
        r"(?:\s+(?:regular|supplementary|backlog|practical|revaluation))?"
        r"\s+exam(?:ination)?s?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b((?:practical|supplementary|backlog|revaluation)\s+exam(?:ination)?s?)\b",
        re.IGNORECASE,
    ),
)

_EXAM_CUE_RE = re.compile(
    r"\b(?:sem(?:ester)?|b\.?\s*e\.?|b\.?\s*tech|b\.?\s*arch|m\.?\s*tech|"
    r"mba|mca|practical|supplementary|backlog|revaluation)\b",
    re.IGNORECASE,
)

_ISSUER_RE = re.compile(
    r"\bVTU\b|Visvesvaraya\s+Technological\s+University",
    re.IGNORECASE,
)


_ORDINAL_SEM_PAIR_RE = re.compile(
    rf"^{_ORDINAL_SEM}(?:\s*/\s*{_ORDINAL_SEM})+$", re.IGNORECASE
)


def _empty_claim() -> ExtractedClaim:
    """Return a claim dictionary with all expected keys set to default values."""
    return {
        "event": None,
        "exam": None,
        "new_date": None,
        "circular_no": None,
        "issuer": None,
        "notice_date": None,
        "is_negated": False,
    }


def _clean_text(value: object) -> Optional[str]:
    """Normalize LLM field values, mapping empty or placeholder values to None."""
    if value is None:
        return None
    text = str(value).strip()
    if text.lower() in _EMPTY_MARKERS:
        return None
    return text


def _normalize_iso_date(value: object) -> Optional[str]:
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


def _extract_explicit_issue_dates(message: str) -> list[str]:
    """Return normalized ISO dates explicitly labeled as notice/circular issue dates."""
    found: list[str] = []
    for pattern in _NOTICE_DATE_PATTERNS:
        for match in pattern.finditer(message):
            prefix = message[max(0, match.start(1) - 60) : match.start(1)]
            if _NON_ISSUE_DATE_PREFIX_RE.search(prefix):
                continue
            iso_date = _normalize_iso_date(match.group(1))
            if iso_date is not None and iso_date not in found:
                found.append(iso_date)
    return found


def _is_present_in_message(value: str, message: str) -> bool:
    """Check whether a non-empty string appears in message ignoring whitespace."""
    compact_val = re.sub(r"\s+", "", value).lower()
    compact_msg = re.sub(r"\s+", "", message).lower()
    return bool(compact_val) and compact_val in compact_msg


def _strip_circular_punctuation(candidate: str) -> str:
    """Trim trailing sentence punctuation while keeping balanced brackets intact."""
    cleaned = candidate.strip().rstrip(".,;:!?\"'")
    while cleaned.endswith(")") and cleaned.count(")") > cleaned.count("("):
        cleaned = cleaned[:-1].rstrip(".,;:!?\"'")
    while cleaned.endswith("]") and cleaned.count("]") > cleaned.count("["):
        cleaned = cleaned[:-1].rstrip(".,;:!?\"'")
    return cleaned


def _extract_circular_no(message: str) -> Optional[str]:
    """Deterministically extract a circular identifier preserving slashes and brackets."""
    vtu_match = _VTU_CIRCULAR_RE.search(message)
    if vtu_match:
        return _strip_circular_punctuation(
            re.sub(r"\s*/\s*", "/", vtu_match.group(0))
        )

    labeled_match = _LABELED_CIRCULAR_RE.search(message)
    if labeled_match:
        raw_cand = labeled_match.group(1) or labeled_match.group(2) or ""
        candidate = _strip_circular_punctuation(raw_cand)
        if (
            candidate
            and any(ch.isdigit() for ch in candidate)
            and _normalize_iso_date(candidate) is None
            and not _ORDINAL_SEM_PAIR_RE.match(candidate)
        ):
            return candidate
    return None


def _mask_non_exam_tokens(message: str, circular_no: Optional[str]) -> str:
    """Remove circular identifiers and dates so they are never classified as exam names."""
    masked = message
    if circular_no:
        escaped_parts = [re.escape(p) for p in circular_no.split("/") if p]
        if escaped_parts:
            masked = re.sub(
                r"\s*/\s*".join(escaped_parts),
                " ",
                masked,
                flags=re.IGNORECASE,
            )
    masked = _VTU_CIRCULAR_RE.sub(" ", masked)
    masked = _MESSAGE_DATE_RE.sub(" ", masked)
    return masked


def _has_negation_or_denial(message: str) -> bool:
    """Return True if message contains negation, denial, or rumour cues about an event."""
    cleaned = _REF_NO_LABEL_RE.sub(" ", message)
    return bool(_NEGATION_OR_RUMOUR_RE.search(cleaned))


def _sanitize_exam(value: object, circular_no: Optional[str]) -> Optional[str]:
    """Reject circular numbers, dates, or bare generic 'exam' words from exam field."""
    text = _clean_text(value)
    if text is None:
        return None

    lowered = text.lower()
    if lowered in _GENERIC_EXAM_WORDS:
        return None
    if _normalize_iso_date(text) is not None:
        return None
    if circular_no:
        compact_exam = re.sub(r"\s+", "", lowered)
        compact_circ = re.sub(r"\s+", "", circular_no.lower())
        if compact_exam == compact_circ or compact_circ in compact_exam:
            return None
    if "vtu/" in lowered:
        return None
    if text.count("/") >= 2 and not _COMPOUND_SEM_FULL_RE.match(text):
        return None
    return text


def _extract_claim_deterministic(message: str) -> tuple[ExtractedClaim, str]:
    """Extract clearly identifiable claim fields deterministically."""
    claim = _empty_claim()

    circular_no = _extract_circular_no(message)
    claim["circular_no"] = circular_no

    issue_dates = _extract_explicit_issue_dates(message)
    if issue_dates:
        claim["notice_date"] = issue_dates[0]

    new_match = _NEW_DATE_RE.search(message)
    if new_match:
        claim["new_date"] = _normalize_iso_date(new_match.group(1))

    if _ISSUER_RE.search(message):
        claim["issuer"] = "VTU"

    for pattern, label in _EVENT_KEYWORDS:
        if pattern.search(message):
            claim["event"] = label
            break

    masked = _mask_non_exam_tokens(message, circular_no)
    for pattern in _EXAM_PATTERNS:
        m = pattern.search(masked)
        if m:
            candidate = re.sub(r"\s+", " ", m.group(1)).strip()
            sanitized = _sanitize_exam(candidate, circular_no)
            if sanitized is not None:
                claim["exam"] = sanitized
                break

    return claim, masked


def _is_deterministic_sufficient(
    message: str, masked: str, det_claim: ExtractedClaim
) -> bool:
    """Return True when deterministic extraction covers all explicit claim signals."""
    if _has_negation_or_denial(message):
        return False

    if not det_claim["event"]:
        return False

    if det_claim["exam"] is None and _EXAM_CUE_RE.search(masked):
        return False

    accounted_dates = set()
    if det_claim["notice_date"]:
        accounted_dates.add(det_claim["notice_date"])
    if det_claim["new_date"]:
        accounted_dates.add(det_claim["new_date"])
    for m in _OLD_DATE_RE.finditer(message):
        old_iso = _normalize_iso_date(m.group(1))
        if old_iso:
            accounted_dates.add(old_iso)

    unaccounted_dates = _extract_dates_in_message(message) - accounted_dates
    if unaccounted_dates:
        return False

    return True


def extract_claim(message: str) -> ExtractedClaim:
    """
    Extract structured claims from forwarded message text.

    Uses fast deterministic extraction when explicit fields are unambiguous,
    and falls back to Ollama only for unstructured, negated, or ambiguous notices.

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
            "is_negated": bool,
        }
    """
    start = time.perf_counter()
    try:
        if not isinstance(message, str) or not message.strip():
            return _empty_claim()

        is_negated = _has_negation_or_denial(message)
        det_claim, masked = _extract_claim_deterministic(message)
        if not is_negated and _is_deterministic_sufficient(message, masked, det_claim):
            det_claim["is_negated"] = False
            return det_claim

        prompt = f"Notice:\n{message.strip()}"
        raw_result = chat_json(prompt=prompt, system_prompt=_SYSTEM_PROMPT)

        claim = _empty_claim()
        claim["is_negated"] = bool(is_negated)

        llm_event = _clean_text(raw_result.get("event"))
        if is_negated:
            if llm_event and llm_event.lower() not in _POSITIVE_EVENTS:
                claim["event"] = llm_event
        else:
            claim["event"] = llm_event or det_claim["event"]

        claim["issuer"] = _clean_text(raw_result.get("issuer")) or det_claim["issuer"]

        circular_no = _clean_text(raw_result.get("circular_no"))
        if det_claim["circular_no"] is not None:
            claim["circular_no"] = det_claim["circular_no"]
        elif circular_no and _is_present_in_message(circular_no, message):
            claim["circular_no"] = circular_no

        claim["exam"] = (
            _sanitize_exam(raw_result.get("exam"), claim["circular_no"])
            or det_claim["exam"]
        )

        llm_new_date = _normalize_iso_date(raw_result.get("new_date"))
        if is_negated:
            if llm_event and llm_event.lower() not in _POSITIVE_EVENTS:
                claim["new_date"] = llm_new_date
        else:
            claim["new_date"] = llm_new_date or det_claim["new_date"]

        explicit_issue_dates = set(_extract_explicit_issue_dates(message))
        llm_notice_date = _normalize_iso_date(raw_result.get("notice_date"))
        if det_claim["notice_date"] is not None:
            claim["notice_date"] = det_claim["notice_date"]
        elif llm_notice_date is not None and llm_notice_date in explicit_issue_dates:
            claim["notice_date"] = llm_notice_date

        return claim
    finally:
        elapsed = time.perf_counter() - start
        logger.info("[P3 PERFORMANCE] extract_claim: %.2f seconds", elapsed)
