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

_SYSTEM_PROMPT = """Extract explicit notice facts as compact single-line JSON (omit null/missing keys) from:
"event","exam","new_date","circular_no","issuer","notice_date".
Rules:
- Use ONLY explicit facts; never guess.
- If negated/rumour-denial ("NOT postponed","false"), never set positive event/new_date.
- "circular_no": verbatim ID. "exam": semester/course only, never ID/date.
- "new_date": revised exam/effective YYYY-MM-DD.
- "notice_date": explicit issue date ONLY ("Notice dated","Dated:") YYYY-MM-DD.
- "event": specific event/subject phrase (e.g. "postponement","cancellation","tuition fee refund application","revaluation application"), never collapse a specific subject to bare "application".
- "issuer": explicitly named university/authority."""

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

_SPACED_MONTH_DATE_PATTERN = (
    rf"(?<!\d)\d\s+\d(?:st|nd|rd|th)?\s+{_MONTH_PATTERN}\s*,?\s*\d{{4}}(?!\d)"
)
_HEADER_DATE_TOKEN_PATTERN = rf"(?:{_DATE_TOKEN_PATTERN}|{_SPACED_MONTH_DATE_PATTERN})"

_VTU_CIRCULAR_RE = re.compile(
    r"\bVTU(?:\s*/\s*[A-Za-z0-9()_.\[\]-]+(?:\s+\d{2})?){1,8}"
    r"(?:\s*/\s*[A-Za-z0-9()_.\[\]-]+)",
    re.IGNORECASE,
)

_LABELED_CIRCULAR_RE = re.compile(
    r"\b(?:Circular|Ref\.?)\s*(?:"
    r"No\.?\s*[:\-]?\s*([A-Za-z0-9()_.\[\]-]+(?:/[A-Za-z0-9()_.\[\]-]+)+|"
    r"[A-Za-z0-9()_.\[\]-]+-\d+[A-Za-z0-9()_.\[\]/]*|\d{3,6}\b)"
    r"|[:\-]?\s*([A-Za-z0-9()_.\[\]-]+(?:/[A-Za-z0-9()_.\[\]-]+)*-\d+[A-Za-z0-9()_.\[\]/]*|"
    r"[A-Za-z0-9()_.\[\]-]+(?:/[A-Za-z0-9()_.\[\]-]+){2,})"
    r")",
    re.IGNORECASE,
)

_NOTICE_DATE_PATTERNS = (
    re.compile(
        rf"\b(?:Notice|Circular|Notification|Letter|Memo)\b[^\n]{{0,80}}?"
        rf"\b(?:dated|dt\.?)\s*[:\-]?\s*({_HEADER_DATE_TOKEN_PATTERN})",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:Notice|Circular|Notification|Letter|Memo)\s+date\s*[:\-]\s*({_HEADER_DATE_TOKEN_PATTERN})",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:Issued\s+(?:on|dated|dt\.?)|Date\s+of\s+issue|Issue\s+date)"
        rf"\s*[:\-]?\s*({_HEADER_DATE_TOKEN_PATTERN})",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bRef\.?\s*(?:No\.?)?\s*[^\n,;]{{1,80}}?\s+"
        rf"(?:dated|dt\.?)\s*[:\-]?\s*({_HEADER_DATE_TOKEN_PATTERN})",
        re.IGNORECASE,
    ),
    re.compile(
        rf"(?:^|[\n,;.|])\s*(?:Dated|Dt\.?)\s*[:\-]?\s*({_HEADER_DATE_TOKEN_PATTERN})",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bDate\s*[:\-]\s*({_HEADER_DATE_TOKEN_PATTERN})",
        re.IGNORECASE,
    ),
)

_NON_ISSUE_DATE_PREFIX_RE = re.compile(
    r"(?:\b(?:postpon(?:ed|ement|ing)|reschedul(?:ed|e|ing)|prepon(?:ed|ement)|"
    r"defer(?:red|ral)|shift(?:ed|ing)|extended|moved|"
    r"(?:originally\s+|earlier\s+|previously\s+)?scheduled|will\s+be\s+held|"
    r"commencing|effective|last\s+date|exam(?:ination)?\s+date|revised(?:\s+examination)?\s+date)"
    r"(?:\s+(?:to|till|until|on|for|from|is)|[:\-])*\s+"
    r"(?:(?:next\s+)?(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\s+)?$"
    r"|\bfrom\s+$"
    r"|\b(?:approval|letter|meeting|proceedings|minutes|ref(?:erence)?|ugc)\b[^.\n]{0,60}?\b(?:dated|dt\.?)\s*[:\-]?\s*$)",
    re.IGNORECASE,
)

_REVISED_EXAM_DATE_RE = re.compile(
    rf"(?:"
    rf"\b(?:postponed|rescheduled|preponed|deferred|shifted|extended)"
    rf"(?:\s+from\s+{_DATE_TOKEN_PATTERN})?"
    rf"\s+(?:to|till|until|on)\s*"
    rf"|\bscheduled\s+(?:for|on|from)\s+{_DATE_TOKEN_PATTERN}\s+(?:to|till|until)\s*"
    rf"|\b(?:revised(?:\s+examination)?\s+date(?:\s+is)?)"
    rf"\s+(?:to|till|until|on|from)?\s*"
    rf"|\b(?:postponed|rescheduled|preponed|deferred|shifted|revised)[^.\n;]{{0,60}}?\bwill\s+be\s+held\s+on\s*"
    rf")({_DATE_TOKEN_PATTERN})",
    re.IGNORECASE,
)

_COMMENCEMENT_DATE_RE = re.compile(
    rf"(?:\b(?:will\s+be\s+held\s+on|commencing\s+(?:from|on)|"
    rf"begin(?:s|ning)?\s+(?:from|on)?|starting\s+(?:from|on)?)\s*)"
    rf"({_DATE_TOKEN_PATTERN})",
    re.IGNORECASE,
)

_DEADLINE_DATE_RE = re.compile(
    rf"(?:\b(?:last\s+date|deadline)(?:\s+[^.\n]{{0,40}})?\s+is\s*"
    rf"(?:extended\s+)?(?:to|till|until|on)?\s*)"
    rf"({_DATE_TOKEN_PATTERN})",
    re.IGNORECASE,
)

_NEW_DATE_RE = re.compile(
    rf"(?:"
    rf"\b(?:postponed|rescheduled|preponed|deferred|shifted|extended)"
    rf"(?:\s+from\s+{_DATE_TOKEN_PATTERN})?"
    rf"\s+(?:to|till|until|on)\s*"
    rf"|\bscheduled\s+(?:for|on|from)\s+{_DATE_TOKEN_PATTERN}\s+(?:to|till|until)\s*"
    rf"|\b(?:revised(?:\s+examination)?\s+date(?:\s+is)?|will\s+be\s+held\s+on|"
    rf"commencing\s+(?:from|on)|last\s+date(?:\s+[^.\n]{{0,40}})?\s+is)"
    rf"\s+(?:to|till|until|on|from)?\s*"
    rf")({_DATE_TOKEN_PATTERN})",
    re.IGNORECASE,
)

_OLD_DATE_RE = re.compile(
    rf"(?:\b(?:originally\s+|earlier\s+|previously\s+)?scheduled\s+(?:for|on|from)\s*"
    rf"|\b(?:postponed|rescheduled|preponed|deferred|shifted)\s+from\s*)"
    rf"({_DATE_TOKEN_PATTERN})",
    re.IGNORECASE,
)

_EVENT_KEYWORDS = (
    (re.compile(r"\bpostpon(?:ed|ement|ing)\b", re.IGNORECASE), "postponement"),
    (re.compile(r"\bcancell?(?:ed|ation|ing)\b", re.IGNORECASE), "cancellation"),
    (re.compile(r"\bre[\s-]*schedul(?:ed|e|ing)\b", re.IGNORECASE), "reschedule"),
    (re.compile(r"\bauto(?:matic)?[\s-]*promot(?:ed|ion)\b", re.IGNORECASE), "auto-promotion"),
    (re.compile(r"\brevaluation\b", re.IGNORECASE), "revaluation"),
    (re.compile(r"\b(?:draft\s*)?time\s*table\b", re.IGNORECASE), "timetable"),
    (re.compile(r"\bapplications?(?:\s+forms?)?\b", re.IGNORECASE), "application"),
)

_POSITIVE_EVENTS = {
    "postponement",
    "cancellation",
    "reschedule",
    "auto-promotion",
}

_MIXED_NEGATION_OR_AMBIGUOUS_RE = re.compile(
    r"\b(?:not\s+fake|however|instead|actually|rather|clarification|"
    r"neither\b[^.\n]{0,40}\bnor|ignore\s+forwarded)\b",
    re.IGNORECASE,
)

_RUMOUR_DENIAL_LABEL_RE = re.compile(
    r"\b(?:rumou?rs?|fake|hoax|false|baseless|untrue|misleading|fabricated|incorrect|wrong)\b",
    re.IGNORECASE,
)

_UNCHANGED_LABEL_RE = re.compile(
    r"\b(?:remain(?:s)?\s+unchanged|as\s+scheduled|as\s+per\s+schedule|"
    r"no\s+change(?:\s+in\s+(?:the\s+)?(?:exam(?:ination)?\s+)?schedule)?)\b",
    re.IGNORECASE,
)

_NO_DECISION_LABEL_RE = re.compile(
    r"\b(?:no\s+(?:final\s+)?decision(?:\s+has\s+been\s+taken)?|"
    r"decision\s+(?:pending|awaited)|yet\s+to\s+be\s+decided|no\s+official\s+confirmation|"
    r"(?:dates?|schedule)\s+(?:(?:is|are)\s+)?(?:not\s+(?:yet\s+)?|un)confirmed)\b",
    re.IGNORECASE,
)

_AMBIGUOUS_HEDGE_CLAIM_RE = re.compile(
    r"\b(?:may|might|could)\s+(?:also\s+)?be\s+(?:postpon(?:ed|ing)|cancell?(?:ed|ing)|reschedul(?:ed|ing))\b"
    r"|\b(?:may|might|could)\s+(?:also\s+)?(?:have\s+)?(?:postpon(?:ed|ing)|cancell?(?:ed|ing)|reschedul(?:ed|e|ing)|push(?:ed|ing)|shift(?:ed|ing)|defer(?:red|ring)|mov(?:ed|ing))\b"
    r"|\b(?:dates?|schedule)\s+(?:(?:is|are)\s+)?(?:not\s+(?:yet\s+)?|un)confirmed\b"
    r"|\b(?:possib(?:le|ly)|potential(?:ly)?)\s+(?:postpon(?:ed|ement|ing)|cancell?(?:ed|ation|ing)|reschedul(?:ed|e|ing)|changes?|revisions?|timetable|time\s+table)\b"
    r"|\bpropos(?:ed|al)\s+(?:postpon(?:ed|ement|ing)|cancell?(?:ed|ation|ing)|reschedul(?:ed|e|ing)|timetable|time\s+table|changes?|revisions?|dates?|schedule)\b"
    r"|\b(?:tentative)\s+(?:postpon(?:ed|ement|ing)|cancell?(?:ed|ation|ing)|reschedul(?:ed|e|ing)|timetable|time\s+table)\b",
    re.IGNORECASE,
)

_GENERIC_REGARDING_WORDS = {
    "notice", "notices", "circular", "circulars", "information", "info",
    "update", "updates", "detail", "details", "announcement", "announcements",
    "notification", "notifications", "order", "orders", "letter", "message",
    "regarding", "reg", "the", "for", "and", "with", "from", "about", "all",
    "student", "students",
}

def _is_meaningful_subject_phrase(phrase: Optional[str]) -> bool:
    if not phrase:
        return False
    tokens = re.findall(r"[a-z0-9]{3,}", phrase.lower())
    return any(
        tok not in _GENERIC_REGARDING_WORDS and any(ch.isalpha() for ch in tok)
        for tok in tokens
    )

_AFFIRMATIVE_POSTPONE_RE = re.compile(
    r"(?<!\bnot\s)(?<!\bnever\s)(?<!\bno\s)\b(?:postpon(?:ed|ement)|reschedul(?:ed|ing)|"
    r"prepon(?:ed|ement)|defer(?:red|ral)|shift(?:ed|ing))\b",
    re.IGNORECASE,
)

_PRIMARY_POSTPONE_NEG_RE = re.compile(
    r"\b(?:not|never|no)\s+(?:\w+\s+){0,3}"
    r"(?:postpon(?:ed|ement|ing)|reschedul(?:ed|ing)|prepon(?:ed|ement)|defer(?:red|ral)|shift(?:ed|ing))\b"
    r"|\b(?:postponement|rescheduling)\s+(?:is\s+|was\s+|has\s+been\s+)?(?:denied|rejected|refused|withdrawn|revoked|false)\b",
    re.IGNORECASE,
)

_CONTRASTIVE_NOT_QUAL_RE = re.compile(
    r"(?:"
    r"(?:[,;(]|\band\b|\bbut\b)\s*(?:(?:are|is|was|were|have\s+been)\s+)?"
    r"\bnot\s+(?:cancell?(?:ed|ation)|withdrawn|revoked)\b\)?"
    r"|(?:[,;(]|\band\b|\bbut\b)\s*\bcancell?(?:ed|ation)\s+(?:is\s+|was\s+)?(?:denied|rejected|ruled\s+out|false)\b\)?"
    r"|\b(?:not\s+(?:cancell?(?:ed|ation)|withdrawn|revoked)|"
    r"(?:cancell?(?:ed|ation)|withdrawal|revocation)\s+(?:is\s+|was\s+)?(?:denied|rejected|ruled\s+out|false))\b"
    r"(?=\s*(?:[,;]|\bbut\b|\bwhile\b|\band\b)\s*(?:only\s+)?[^\n.]{0,50}?"
    r"(?:postpon(?:ed|ement)|reschedul(?:ed|ing)|prepon(?:ed|ement)|defer(?:red|ral)|shift(?:ed|ing)))"
    r")",
    re.IGNORECASE,
)

_NEGATED_EVENT_LABEL_MAP = {
    "postponement": "no postponement",
    "cancellation": "not cancelled",
    "reschedule": "not rescheduled",
    "auto-promotion": "no auto-promotion",
    "revaluation": "no revaluation",
    "timetable": "no timetable change",
    "application": "no application change",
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
    r"|no\s+(?:final\s+)?decision(?:\s+has\s+been\s+taken)?|yet\s+to\s+be\s+decided|no\s+official\s+confirmation"
    r"|(?:dates?|schedule)\s+(?:(?:is|are)\s+)?(?:not\s+(?:yet\s+)?|un)confirmed"
    r"|(?:postponement|cancellation|rescheduling)\s+(?:is\s+|was\s+|has\s+been\s+)?(?:denied|rejected|refused|withdrawn|revoked)"
    r"|remain(?:s)?\s+unchanged|as\s+scheduled|as\s+per\s+schedule"
    r"|rumou?rs?|fake|hoax|false|baseless|untrue|misleading|fabricated|clarification|ignore\s+forwarded"
    r")\b",
    re.IGNORECASE,
)

_ORDINAL_SEM = (
    r"(?:1st|2nd|3rd|[4-8]th|first|second|third|fourth|fifth|sixth|seventh|eighth|"
    r"I{1,3}|IV|VI{0,3})"
)
_DEGREE_PHRASE = (
    r"(?:B\.?\s*E\.?|B\.?\s*Tech|BTech|B\.?\s*Arch|B\.?\s*Pharm(?:a)?|BPharm(?:a)?|"
    r"B\.?\s*Voc|BVoc|M\.?\s*Tech|MTech|M\.?\s*Arch|M\.?\s*Pharm(?:a)?|MPharm(?:a)?|"
    r"Pharm\.?\s*D|PharmD|MBA|MCA)"
)
_EXAM_MODE_SUFFIX = (
    r"(?:[-\s]+(?:regular|supplementary|backlog|arrear|revaluation|practical))?"
)
_COMPOUND_SEM_BODY = (
    rf"{_ORDINAL_SEM}(?:\s*(?:/|&|,|\band\b|\bto\b)\s*{_ORDINAL_SEM})*"
    rf"[-\s]*sem(?:ester)?s?"
    rf"(?:\s+{_DEGREE_PHRASE})?"
    rf"{_EXAM_MODE_SUFFIX}"
)
_COMPOUND_SEM_FULL_RE = re.compile(rf"^{_COMPOUND_SEM_BODY}$", re.IGNORECASE)

_LEADING_DEGREE_PHRASE = (
    r"(?:(?-i:B\.?\s*E\.?)(?:\s*/\s*(?-i:B\.?\s*Tech\.?))?|B\.?\s*Tech\.?|BTech|B\.?\s*Arch\.?|"
    r"B\.?\s*Pharm(?:a)?|BPharm(?:a)?|B\.?\s*Voc|BVoc|M\.?\s*Tech\.?|MTech|"
    r"M\.?\s*Arch\.?|M\.?\s*Pharm(?:a)?|MPharm(?:a)?|Pharm\.?\s*D|PharmD|MBA|MCA)"
)

_EXAM_PATTERNS = (
    re.compile(
        rf"\b({_LEADING_DEGREE_PHRASE}[.,]?\s+{_COMPOUND_SEM_BODY})\b",
        re.IGNORECASE,
    ),
    re.compile(rf"\b({_COMPOUND_SEM_BODY})\b", re.IGNORECASE),
    re.compile(
        rf"\b((?:{_LEADING_DEGREE_PHRASE}[.,]?\s+)?sem(?:ester)?[-\s]+{_ORDINAL_SEM}(?:\s+{_DEGREE_PHRASE})?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(all\s+(?:engineering\s+)?semester(?:\s+examinations?)?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b((?:B\.?\s*E\.?(?:\s*/\s*B\.?\s*Tech)?|{_DEGREE_PHRASE})"
        r"(?:\s+(?:regular|supplementary|backlog|practical|revaluation))?"
        r"\s+exam(?:ination)?s?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b((?:practical|supplementary|backlog|revaluation)\s+exam(?:ination)?s?)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(B\.?\s*E\.?(?:\s*/\s*B\.?\s*Tech\.?)?)"),
    re.compile(
        r"\b(B\.?\s*Tech|BTech|B\.?\s*Arch|B\.?\s*Pharm(?:a)?|BPharm(?:a)?|"
        r"B\.?\s*Voc|BVoc|M\.?\s*Tech|MTech|M\.?\s*Arch|M\.?\s*Pharm(?:a)?|MPharm(?:a)?|"
        r"Pharm\.?\s*D|PharmD|MBA|MCA)\b",
        re.IGNORECASE,
    ),
)

_EXAM_CUE_RE = re.compile(
    r"\b(?:sem(?:ester)?|b\.\s*e\.?|b\.?\s*tech|b\.?\s*arch|"
    r"b\.?\s*pharma?|bpharma?|b\.?\s*voc|bvoc|m\.?\s*tech|m\.?\s*pharma?|mpharma?|"
    r"pharm\.?\s*d|pharmd|mba|mca|practical|supplementary|backlog|revaluation)\b",
    re.IGNORECASE,
)
_BE_UPPER_EXAM_RE = re.compile(r"\bB\.?\s*E\.?\b")


def _has_exam_cue(text: str) -> bool:
    """Return True if text mentions an exam degree/semester/mode, ignoring verb 'be'."""
    return bool(_EXAM_CUE_RE.search(text) or _BE_UPPER_EXAM_RE.search(text))

_ISSUER_RE = re.compile(
    r"\bVTU\b|Visvesvaraya\s+Technological\s+University",
    re.IGNORECASE,
)


_ORDINAL_SEM_PAIR_RE = re.compile(
    rf"^{_ORDINAL_SEM}(?:\s*/\s*{_ORDINAL_SEM})+$", re.IGNORECASE
)


_GENERIC_ISSUER_WORDS = frozenset({
    "university",
    "the university",
    "state university",
    "our university",
    "this university",
    "college",
    "the college",
    "institute",
    "institution",
    "authority",
    "board",
})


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
    normalized = re.sub(
        rf"^(\d)\s+(\d)\s+({_MONTH_PATTERN}\b)",
        r"\1\2 \3",
        normalized,
        flags=re.IGNORECASE,
    )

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


_REF_SECTION_START_RE = re.compile(
    r"\bRef(?:erence)?s?\s*:",
    re.IGNORECASE,
)
_SECTION_BOUNDARY_RE = re.compile(
    r"(?:\b(?:CIRCULAR|Sub(?:ject)?|Date|Note|Sd/-)\s*:|\n\s*\n)",
    re.IGNORECASE,
)
_NUMBERED_REF_CIRC_RE = re.compile(
    r"(?:^|[\s.])\d{1,2}\s*\)\s*VTU/[^\n,;]{1,80},?\s*(?:dated|dt\.?)\s*[:\-]?\s*$",
    re.IGNORECASE,
)


def _is_reference_list_date(wide_prefix: str) -> bool:
    """Return True when a matched date belongs to a cited Ref: circular list, not the notice header."""
    if _NUMBERED_REF_CIRC_RE.search(wide_prefix):
        return True
    ref_matches = list(_REF_SECTION_START_RE.finditer(wide_prefix))
    if not ref_matches:
        return False
    after_ref = wide_prefix[ref_matches[-1].end() :]
    return not bool(_SECTION_BOUNDARY_RE.search(after_ref))


def _extract_explicit_issue_dates(message: str) -> list[str]:
    """Return normalized ISO dates explicitly labeled as notice/circular issue dates."""
    norm_msg = re.sub(r"\b(\d{1,2}\s+)0(CT(?:OBER)?)\b", r"\1O\2", message, flags=re.IGNORECASE)
    norm_msg = re.sub(r"\b(\d{1,2}\s+)N0(V(?:EMBER)?)\b", r"\1NO\2", norm_msg, flags=re.IGNORECASE)
    found: list[str] = []
    for pattern in _NOTICE_DATE_PATTERNS:
        for match in pattern.finditer(norm_msg):
            prefix = norm_msg[max(0, match.start(1) - 60) : match.start(1)]
            if _NON_ISSUE_DATE_PREFIX_RE.search(prefix):
                continue
            wide_prefix = norm_msg[max(0, match.start(1) - 260) : match.start(1)]
            if _is_reference_list_date(wide_prefix):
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
        cand = _strip_circular_punctuation(
            re.sub(r"\s*/\s*", "/", vtu_match.group(0))
        )
        if cand and "*" not in cand:
            return cand

    labeled_match = _LABELED_CIRCULAR_RE.search(message)
    if labeled_match:
        raw_cand = labeled_match.group(1) or labeled_match.group(2) or ""
        candidate = _strip_circular_punctuation(raw_cand)
        if (
            candidate
            and "*" not in candidate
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
    """Return True if message denies/debunks an event, preserving positive contrastive statements."""
    cleaned = _REF_NO_LABEL_RE.sub(" ", message)
    if (
        _AFFIRMATIVE_POSTPONE_RE.search(cleaned)
        and not _PRIMARY_POSTPONE_NEG_RE.search(cleaned)
        and not _AMBIGUOUS_HEDGE_CLAIM_RE.search(cleaned)
    ):
        cleaned = _CONTRASTIVE_NOT_QUAL_RE.sub(" ", cleaned)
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

    for pattern, label in _EVENT_KEYWORDS:
        if pattern.search(message):
            claim["event"] = label
            break

    if claim["event"] in {"postponement", "cancellation", "reschedule"}:
        new_match = _REVISED_EXAM_DATE_RE.search(message)
        if not new_match and not _DEADLINE_DATE_RE.search(message):
            # Allow simple exam-date fallback (e.g. "will be held on <date>") when not a deadline.
            held_match = re.search(
                rf"\bwill\s+be\s+held\s+on\s*({_DATE_TOKEN_PATTERN})",
                message,
                re.IGNORECASE,
            )
            new_match = held_match
    else:
        new_match = _NEW_DATE_RE.search(message)
    if new_match:
        claim["new_date"] = _normalize_iso_date(new_match.group(1))

    masked = _mask_non_exam_tokens(message, circular_no)

    uni_m = re.search(
        r"\b((?:[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,2}\s+University)|"
        r"(?:University\s+of\s+[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+){0,2}))\b",
        masked,
    )
    cand_uni = uni_m.group(1).strip() if uni_m else None
    if cand_uni and cand_uni.lower() not in {
        "the university",
        "state university",
        "our university",
        "this university",
        "visvesvaraya technological university",
    }:
        claim["issuer"] = cand_uni
    elif _ISSUER_RE.search(message):
        claim["issuer"] = "VTU"

    if (
        claim["event"] is None
        and (
            circular_no is not None
            or (claim["issuer"] is not None and claim["notice_date"] is not None)
            or (claim["issuer"] is not None and claim["issuer"] != "VTU")
        )
        and not _has_negation_or_denial(message)
        and not _AMBIGUOUS_HEDGE_CLAIM_RE.search(message)
        and not _PENDING_APPROVAL_RE.search(message)
    ):
        reg_m = re.search(
            r"\bregarding\s+((?:(?!\.\s|\.$)[^\n;!?]){4,160})",
            message,
            re.IGNORECASE,
        )
        if reg_m:
            cand_subj = _clean_text(reg_m.group(1))
            if _is_meaningful_subject_phrase(cand_subj):
                claim["event"] = cand_subj

    for pattern in _EXAM_PATTERNS:
        m = pattern.search(masked)
        if m:
            candidate = re.sub(r"\s+", " ", m.group(1)).strip()
            sanitized = _sanitize_exam(candidate, circular_no)
            if sanitized is not None:
                scheme_m = re.search(r"\b(20\d{2}\s+scheme)\b", masked, re.IGNORECASE)
                if scheme_m and scheme_m.group(1).lower() not in sanitized.lower():
                    sanitized = f"{sanitized} {scheme_m.group(1)}"
                claim["exam"] = sanitized
                break

    return claim, masked


def _has_unaccounted_dates(message: str, det_claim: ExtractedClaim) -> bool:
    """Return True if message contains dates not accounted for by deterministic fields."""
    accounted_dates = set()
    if det_claim["notice_date"]:
        accounted_dates.add(det_claim["notice_date"])
    if det_claim["new_date"]:
        accounted_dates.add(det_claim["new_date"])
    for m in _OLD_DATE_RE.finditer(message):
        old_iso = _normalize_iso_date(m.group(1))
        if old_iso:
            accounted_dates.add(old_iso)
    return bool(_extract_dates_in_message(message) - accounted_dates)


_PENDING_APPROVAL_RE = re.compile(
    r"\b(?:pending(?:\s+\w+){0,3}\s+(?:approval|ratification|confirmation)|"
    r"awaiting(?:\s+\w+){0,3}\s+(?:approval|ratification|confirmation)|"
    r"subject\s+to(?:\s+\w+){0,2}\s+approval)\b",
    re.IGNORECASE,
)


def _is_deterministic_sufficient(
    message: str, masked: str, det_claim: ExtractedClaim
) -> bool:
    """Return True when deterministic extraction covers all explicit claim signals."""
    if _has_negation_or_denial(message) or _AMBIGUOUS_HEDGE_CLAIM_RE.search(message):
        return False
    if _PENDING_APPROVAL_RE.search(message):
        return False

    if (
        det_claim["issuer"] is not None
        and det_claim["issuer"] != "VTU"
        and det_claim["event"] is not None
        and det_claim["circular_no"] is None
        and not _extract_dates_in_message(message)
    ):
        return True

    if not det_claim["event"] and not (det_claim["circular_no"] and det_claim["notice_date"]):
        return False

    exam_cue_text = masked
    if det_claim["event"] == "revaluation":
        exam_cue_text = re.sub(r"\brevaluation\b", " ", exam_cue_text, flags=re.IGNORECASE)
    if det_claim["exam"] is None and _has_exam_cue(exam_cue_text):
        return False

    return not _has_unaccounted_dates(message, det_claim)


def _derive_negated_event_label(message: str, det_event: Optional[str]) -> Optional[str]:
    """Map unambiguous denial/rumour messages to a safe non-positive event label."""
    if _NO_DECISION_LABEL_RE.search(message):
        return "no decision"
    if _RUMOUR_DENIAL_LABEL_RE.search(message):
        return "false rumour"
    if _UNCHANGED_LABEL_RE.search(message):
        return "no change"
    if det_event and det_event in _NEGATED_EVENT_LABEL_MAP:
        return _NEGATED_EVENT_LABEL_MAP[det_event]
    return None


def _derive_hedged_event_label(message: str) -> Optional[str]:
    """Map unambiguous hedged/tentative phrasing to a qualified non-confirmed event label."""
    if not _AMBIGUOUS_HEDGE_CLAIM_RE.search(message):
        return None
    if re.search(r"\b(?:postpon(?:ed|ement|ing)|push(?:ed|ing)|defer(?:red|ring)|shift(?:ed|ing)|mov(?:ed|ing))\b", message, re.IGNORECASE):
        base = "postponement"
    elif re.search(r"\bcancell?(?:ed|ation|ing)\b", message, re.IGNORECASE):
        base = "cancellation"
    elif re.search(r"\bre[\s-]*schedul(?:ed|e|ing)\b", message, re.IGNORECASE):
        base = "reschedule"
    elif re.search(r"\b(?:draft\s*)?time\s*table\b", message, re.IGNORECASE):
        base = "timetable"
    else:
        return None

    qual_m = re.search(
        r"\b(possib(?:le|ly)|potential(?:ly)?|propos(?:ed|al)|tentative)\b",
        message,
        re.IGNORECASE,
    )
    if qual_m:
        qual_word = qual_m.group(1).lower()
        if qual_word.startswith("propos"):
            return f"proposed {base}"
        if qual_word.startswith("possib"):
            return f"possible {base}"
        if qual_word.startswith("potential"):
            return f"potential {base}"
        return f"tentative {base}"
    return f"possible {base}"


def _is_deterministic_hedge_sufficient(
    message: str, masked: str, det_claim: ExtractedClaim
) -> bool:
    """Return True when a hedged notice can be extracted deterministically without LLM."""
    if _has_negation_or_denial(message) or _PENDING_APPROVAL_RE.search(message):
        return False
    if _extract_dates_in_message(message):
        return False
    if not _derive_hedged_event_label(message):
        return False
    if det_claim["exam"] is None and _has_exam_cue(masked):
        return False
    if det_claim["issuer"] is None and re.search(r"\bUniversity\b", message, re.IGNORECASE):
        # Generic "the university" / "a university" without a proper name is allowed as issuer=None
        if re.search(r"\b[A-Z][a-z]+\s+University\b", message):
            return False
    return True


def _is_deterministic_negation_sufficient(
    message: str, masked: str, det_claim: ExtractedClaim
) -> bool:
    """Return True when a negated/denial notice can be extracted safely without LLM."""
    if not _has_negation_or_denial(message):
        return False
    if _MIXED_NEGATION_OR_AMBIGUOUS_RE.search(message):
        return False
    exam_cue_text = masked
    if det_claim["event"] == "revaluation":
        exam_cue_text = re.sub(r"\brevaluation\b", " ", exam_cue_text, flags=re.IGNORECASE)
    if det_claim["exam"] is None and _has_exam_cue(exam_cue_text):
        return False
    if det_claim["issuer"] is None and re.search(r"\bUniversity\b", message, re.IGNORECASE):
        return False

    label = _derive_negated_event_label(message, det_claim["event"])
    if not label:
        return False

    return not _has_unaccounted_dates(message, det_claim)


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
        if is_negated and _is_deterministic_negation_sufficient(message, masked, det_claim):
            neg_label = _derive_negated_event_label(message, det_claim["event"])
            return {
                "event": neg_label,
                "exam": det_claim["exam"],
                "new_date": None,
                "circular_no": det_claim["circular_no"],
                "issuer": det_claim["issuer"],
                "notice_date": det_claim["notice_date"],
                "is_negated": True,
            }
        if not is_negated and _is_deterministic_hedge_sufficient(message, masked, det_claim):
            return {
                "event": _derive_hedged_event_label(message),
                "exam": det_claim["exam"],
                "new_date": None,
                "circular_no": det_claim["circular_no"],
                "issuer": det_claim["issuer"],
                "notice_date": det_claim["notice_date"],
                "is_negated": False,
            }
        if (
            not is_negated
            and det_claim["circular_no"]
            and det_claim["event"] is None
            and not re.search(r"\brevaluat", message, re.IGNORECASE)
            and re.search(
                r"\b(?:regulations?|notification|ombudsperson|advisory\s+committee|dated?\s+\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})\b",
                message,
                re.IGNORECASE,
            )
        ):
            if det_claim["notice_date"] is None and det_claim["new_date"] is not None:
                det_claim["notice_date"] = det_claim["new_date"]
                det_claim["new_date"] = None
            if det_claim["notice_date"] is None:
                m_dt = re.search(r"\bdated?\s+(\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})\b", message, re.IGNORECASE)
                if m_dt:
                    from datetime import datetime as _dt
                    for fmt in ("%d %b %Y", "%d %B %Y"):
                        try:
                            det_claim["notice_date"] = _dt.strptime(m_dt.group(1), fmt).strftime("%Y-%m-%d")
                            break
                        except ValueError:
                            continue
            det_claim["is_negated"] = False
            return det_claim

        prompt = f"Notice:\n{message.strip()}"
        raw_result = chat_json(prompt=prompt, system_prompt=_SYSTEM_PROMPT)

        claim = _empty_claim()
        claim["is_negated"] = bool(is_negated)

        is_hedged = bool(
            _AMBIGUOUS_HEDGE_CLAIM_RE.search(message) or _PENDING_APPROVAL_RE.search(message)
        )
        llm_event = _clean_text(raw_result.get("event"))
        if llm_event and llm_event.lower() == "rescheduling":
            llm_event = "reschedule"
        if llm_event and not _is_meaningful_subject_phrase(llm_event):
            llm_event = None
        if (
            llm_event
            and llm_event.lower() in {"cancellation", "auto-promotion"}
            and det_claim["event"] != llm_event.lower()
        ):
            llm_event = None
        if is_negated:
            if llm_event and llm_event.lower() not in _POSITIVE_EVENTS:
                claim["event"] = llm_event
        elif is_hedged:
            qual_m = re.search(
                r"\b(possib(?:le|ly)|potential(?:ly)?|propos(?:ed|al)|tentative)\b",
                message,
                re.IGNORECASE,
            )
            if llm_event and llm_event.lower() in {"postponement", "cancellation", "reschedule", "timetable"} and qual_m:
                qual_word = qual_m.group(1).lower()
                if qual_word.startswith("propos"):
                    claim["event"] = f"proposed {llm_event.lower()}"
                elif qual_word.startswith("possib"):
                    claim["event"] = f"possible {llm_event.lower()}"
                elif qual_word.startswith("potential"):
                    claim["event"] = f"potential {llm_event.lower()}"
                else:
                    claim["event"] = f"tentative {llm_event.lower()}"
            elif llm_event and llm_event.lower() in {"postponement", "cancellation", "reschedule", "timetable"}:
                claim["event"] = f"possible {llm_event.lower()}"
            else:
                claim["event"] = llm_event
        else:
            claim["event"] = llm_event or det_claim["event"]
            if claim["event"] is None and not is_negated and not is_hedged:
                reg_m = re.search(r"\bregarding\s+([^.\n;!?]{4,160})", message, re.IGNORECASE)
                if reg_m:
                    cand_subj = _clean_text(reg_m.group(1))
                    if _is_meaningful_subject_phrase(cand_subj):
                        claim["event"] = cand_subj

        llm_issuer = _clean_text(raw_result.get("issuer"))
        if llm_issuer and (
            llm_issuer.lower() in _GENERIC_ISSUER_WORDS
            or (
                not _is_present_in_message(llm_issuer, message)
                and not (llm_issuer.lower() == "vtu" and _ISSUER_RE.search(message))
            )
        ):
            llm_issuer = None
        claim["issuer"] = llm_issuer or det_claim["issuer"]

        circular_no = _clean_text(raw_result.get("circular_no"))
        if det_claim["circular_no"] is not None and "*" not in det_claim["circular_no"]:
            claim["circular_no"] = det_claim["circular_no"]
        elif (
            circular_no
            and "*" not in circular_no
            and _normalize_iso_date(circular_no) is None
            and _is_present_in_message(circular_no, message)
        ):
            claim["circular_no"] = circular_no

        llm_exam = _sanitize_exam(raw_result.get("exam"), claim["circular_no"])
        if (
            det_claim["exam"]
            and llm_exam
            and llm_exam.lower() in det_claim["exam"].lower()
            and len(det_claim["exam"]) > len(llm_exam)
        ):
            claim["exam"] = det_claim["exam"]
        else:
            claim["exam"] = llm_exam or det_claim["exam"]

        explicit_dates = _extract_dates_in_message(message)
        llm_new_date = _normalize_iso_date(raw_result.get("new_date"))
        if llm_new_date is not None and llm_new_date not in explicit_dates:
            llm_new_date = None
        if is_negated:
            if llm_event and llm_event.lower() not in _POSITIVE_EVENTS:
                claim["new_date"] = llm_new_date
        elif is_hedged:
            claim["new_date"] = None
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
