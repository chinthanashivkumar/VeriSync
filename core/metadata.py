"""
Module: core/metadata.py
Owner: P1 (parsing/OCR/metadata/chunking)

Purpose:
Extract structured metadata from parsed circulars such as circular number,
issue date, subject, and referenced circular numbers.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple, Union

_MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_CIRCULAR_RE = re.compile(
    r"(?:Ref\.?\s*(?:No\.?)?[\s/:.-]*|No\.?[\s/:.-]*)?"
    r"(VTU\s*/\s*[A-Za-z0-9()._-]+(?:\s*/\s*[A-Za-z0-9()._-]+(?:[ \t]+(?!(?:202[4-9]|Date|Dated|Dt)\b)[0-9SOIlZBgbQqD|]{1,4})*){1,8})",
    re.IGNORECASE,
)

_REFNO_FALLBACK_RE = re.compile(
    r"Ref\.?\s*No\.?\s*[:\-/]?\s*"
    r"([A-Za-z0-9()._-]+(?:\s*/\s*[A-Za-z0-9()._-]+){2,8})",
    re.IGNORECASE,
)

_DIGIT_OCR_MAP = str.maketrans({
    "O": "0", "o": "0",
    "Q": "0", "q": "0", "D": "0",
    "I": "1", "l": "1", "L": "1", "|": "1", "!": "1",
    "Z": "2", "z": "2",
    "S": "5", "s": "5",
    "G": "6", "b": "6",
    "B": "8",
})

_VTU_WITH_YEAR_RE = re.compile(
    r"(?:Ref\.?\s*(?:No\.?)?[\s/:.-]*|No\.?[\s/:.-]*)?"
    r"(VTU\s*/\s*(?:[^\n/]+/){1,6}?20\d{2}-(?:20\d{2}|\d{2}))"
    r"(?:/([ \t]*\n?[ \t]*[^\n]{0,25}(?:\n[ \t]*(?!(?:Date|Dated|Dt|Sub|Subject|Ref|Reference|To|CIRCULAR|NOTIFICATION)\b)"
    r"(?!\d{1,2}(?:[.\s]+\d)?[.\s]+(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\b)[0-9OoQqDIlL|!ZzSsGbB() \-]{1,10})?))?",
    re.IGNORECASE,
)

_HARD_BOUNDARY_RE = re.compile(
    r"(?:"
    r"Date(?:d)?|Dt\.?|"
    r"Sub(?:ject)?|Ref(?:erence)?|CIRCULAR|NOTIFICATION|"
    r"(?<!\d)202[4-9](?!\d)|"
    r"\b\d{1,2}(?:[.\s]+\d)?[.\s]+(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\b|"
    r"\n\s*\n"
    r")",
    re.IGNORECASE,
)


_SERIAL_EXTRA_MAP = str.maketrans({
    "&": "0",
    "/": "1",
})


def _normalize_serial_token(raw_tail: str) -> Optional[str]:
    """
    Stage 2: Cut raw trailing serial at hard boundaries, strip stray
    parentheses/hyphens, normalize OCR digit lookalikes across the entire
    token, and validate digits.
    """
    if not raw_tail:
        return None
    cut = _HARD_BOUNDARY_RE.split(raw_tail, maxsplit=1)[0]
    compact = re.sub(r"[\s()\[\]\-]+", "", cut).strip(" .,:;/")
    if not compact or re.fullmatch(r"\d{1,2}/\d{1,2}/\d{2,4}", compact):
        return None
    if re.fullmatch(r"[0-9OoQqDIlL|!/&ZzSsGbB]+", compact):
        translated = compact.translate(_DIGIT_OCR_MAP).translate(_SERIAL_EXTRA_MAP)
        has_digit = bool(re.search(r"[0-9]", compact))
        if translated.isdigit() and (has_digit or len(translated) >= 3):
            return re.sub(r"^(\d{1,4})202[4-9]$", r"\1", translated)
    return None


def _normalize_circular_no(raw: str) -> Optional[str]:
    """Normalize OCR whitespace, missing slashes, and trailing digits in a VTU circular number."""
    val = re.sub(r"\s*/\s*", "/", raw).strip(" .,:;/")
    val = re.sub(r"/{2,}", "/", val)
    # Fix leading OCR case noise on VTU prefix
    val = re.sub(r"^vtu/", "VTU/", val, flags=re.IGNORECASE)
    # Handle l or | immediately after academic year as a slash separator (e.g., 2026-2027l -> 2026-2027/)
    val = re.sub(r"(20\d{2}-(?:20\d{2}|\d{2}))[l|]+(?=/|$|\s|\d)", r"\1/", val)
    val = val.strip(" .,:;/")
    # Restore missing slash between academic year and trailing digits (e.g., 2026-2027380 -> 2026-2027/380)
    val = re.sub(r"(20\d{2}-20\d{2})(\d{1,5})\b", r"\1/\2", val)
    val = re.sub(r"(20\d{2}-(?!20)\d{2})(\d{1,5})\b", r"\1/\2", val)

    # Clean up spaces, stray punctuation, and OCR digit lookalikes across the trailing serial token
    parts = val.split("/")
    if len(parts) >= 3 and not re.fullmatch(r"20\d{2}-(?:20\d{2}|\d{2})", parts[-1]):
        tail = re.sub(r"[\s()\[\]\-]+", "", parts[-1])
        tail = re.sub(r"(?<=\d)(?:Date|Dated|Dt)[A-Za-z]*$", "", tail, flags=re.IGNORECASE)
        if re.fullmatch(r"date[da-z]*|dt\.?", tail, re.IGNORECASE):
            parts.pop()
        else:
            if len(tail) >= 2 and re.fullmatch(r"[0-9OoQqDIlL|!ZzSsGbB]+", tail):
                translated = tail.translate(_DIGIT_OCR_MAP)
                has_digit = bool(re.search(r"[0-9]", tail))
                after_acad_year = bool(re.fullmatch(r"20\d{2}-(?:20)?\d{2}", parts[-2]))
                if translated.isdigit() and (has_digit or after_acad_year):
                    tail = re.sub(r"^(\d{1,4})202[4-9]$", r"\1", translated)
            if re.fullmatch(r"20\d{2}-(?:20\d{2}|\d{2})", parts[-2]) and re.search(r"[A-Za-z]", tail):
                parts.pop()
            else:
                parts[-1] = tail
        val = "/".join(parts)

    # Reject bare dates or URLs
    if not val or "http" in val.lower() or re.match(r"^\d{1,2}/\d{1,2}/\d{2,4}$", val):
        return None
    return val


def _parse_date_from_chunk(chunk: str) -> Optional[str]:
    """Parse a single date string into ISO YYYY-MM-DD, or return None."""
    # Fix OCR lookalikes in numeric date tokens (e.g., "1O.08.2026", "1O.AUG 2026", "ZOZ6")
    cleaned = re.sub(
        r"\b([0-9OoQqDIl]{1,2})([./-])([0-9OoQqDIl]{1,2})\2([2Z][0O][2Z][0-9OIl])\b",
        lambda m: (
            m.group(1).translate(_DIGIT_OCR_MAP)
            + m.group(2)
            + m.group(3).translate(_DIGIT_OCR_MAP)
            + m.group(2)
            + m.group(4).translate(_DIGIT_OCR_MAP)
        ),
        chunk,
    )
    cleaned = re.sub(
        r"\b([0-9OoQqDIl]{1,2})(?=(?:st|nd|rd|th)?[.\s,]+[A-Za-z]{3,9}\b)",
        lambda m: m.group(1).translate(_DIGIT_OCR_MAP),
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\b[2Z][0O][2Z][0-9OIl]\b",
        lambda m: m.group(0).translate(_DIGIT_OCR_MAP),
        cleaned,
    )
    # Collapse spaced single digits before month/year (e.g. "2 2 AUG 2026" -> "22 AUG 2026", "- 4 NOV" -> "4 NOV")
    cleaned = re.sub(r"(?<!\d)(\d)\s+(\d)\s+(?=[A-Za-z]{3,9}\b)", r"\1\2 ", cleaned)
    cleaned = re.sub(r"(?:^|[:\-\s])[-]\s*(\d{1,2}\s+[A-Za-z]{3,9})", r" \1", cleaned)

    # DD.MM.YYYY | DD-MM-YYYY | DD/MM/YYYY | DD-MM-YY
    m = re.search(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{2,4})\b", cleaned)
    if m:
        day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if year < 100:
            year += 2000
        if 1 <= month <= 12 and 1 <= day <= 31 and 2020 <= year <= 2030:
            return f"{year:04d}-{month:02d}-{day:02d}"

    # DD Month YYYY (e.g., 18 AUG 2026, 10.AUG 2026, 18th August, 2026)
    m = re.search(
        r"\b(\d{1,2})(?:st|nd|rd|th)?[.\s,]+([A-Za-z]{3,9})[.\s,]+(20\d{2})\b",
        cleaned,
        re.IGNORECASE,
    )
    if m:
        day = int(m.group(1))
        month = _MONTHS.get(m.group(2).lower())
        year = int(m.group(3))
        if month and 1 <= day <= 31 and 2020 <= year <= 2030:
            return f"{year:04d}-{month:02d}-{day:02d}"

    # Month DD, YYYY (e.g., AUG 18, 2026)
    m = re.search(
        r"\b([A-Za-z]{3,9})[.\s,]+(\d{1,2})(?:st|nd|rd|th)?[.\s,]+(20\d{2})\b",
        cleaned,
        re.IGNORECASE,
    )
    if m:
        month = _MONTHS.get(m.group(1).lower())
        day = int(m.group(2))
        year = int(m.group(3))
        if month and 1 <= day <= 31 and 2020 <= year <= 2030:
            return f"{year:04d}-{month:02d}-{day:02d}"

    return None


def _extract_issue_date(page1_text: str) -> Optional[str]:
    """
    Prefer dates immediately following Date:/Dated:/Dt. labels on Page 1
    (including when OCR splits the date across nearby lines).
    Fall back to standalone header dates in the top 15 lines if no label exists.
    """
    lines = page1_text.splitlines()
    for idx, line in enumerate(lines[:25]):
        if re.search(r"\b(?:Date|Dated|Dt\.?)\s*[:\-]?", line, re.IGNORECASE):
            after_label = re.sub(r"^.*?\b(?:Date|Dated|Dt\.?)\s*[:\-]?\s*", "", line, flags=re.IGNORECASE)
            # Check same line first before looking at following lines
            parsed = _parse_date_from_chunk(after_label)
            if parsed:
                return parsed

            # Check up to 3 following lines (stopping before Sub:/Ref:)
            follow = []
            for nxt in lines[idx + 1 : idx + 4]:
                if re.match(r"^\s*(?:Sub(?:ject)?|Ref(?:erence)?)\s*[:\-]", nxt, re.IGNORECASE):
                    break
                follow.append(nxt)
            if follow:
                parsed = _parse_date_from_chunk("\n".join(follow))
                if parsed:
                    return parsed

            # Handle split "2026" above/near Date: and "10 JAN" / "- 4 NOV" below Date:
            near = "\n".join(lines[max(0, idx - 2) : idx + 4])
            near_clean = re.sub(r"(?<!\d)(\d)\s+(\d)\s+(?=[A-Za-z]{3,9}\b)", r"\1\2 ", near)
            dm = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?[.\s,]+([A-Za-z]{3,9})\b", near_clean, re.IGNORECASE)
            ym = re.search(r"(?<!\d[-/])(202[0-9])(?![-/]\d)", near_clean)
            if dm and ym:
                day = int(dm.group(1))
                month = _MONTHS.get(dm.group(2).lower())
                year = int(ym.group(1))
                if month and 1 <= day <= 31:
                    return f"{year:04d}-{month:02d}-{day:02d}"

    # Fallback: scan the entire Page-1 header block (first 15 lines, before Sub:/Subject: if present)
    top_lines = "\n".join(lines[:15])
    sub_match = re.search(r"\bSub(?:ject)?\s*[:\-]", top_lines, re.IGNORECASE)
    header = top_lines[: sub_match.start()] if sub_match else top_lines
    parsed = _parse_date_from_chunk(header)
    if parsed:
        return parsed

    # Split year + day-month anywhere in the 15-line header (e.g. "2026" and "4 NOV" on separate lines)
    header_clean = re.sub(r"(?<!\d)(\d)\s+(\d)\s+(?=[A-Za-z]{3,9}\b)", r"\1\2 ", header)
    dm = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?[.\s,]+([A-Za-z]{3,9})\b", header_clean, re.IGNORECASE)
    ym = re.search(r"(?<!\d[-/])(202[0-9])(?![-/]\d)", header_clean)
    if dm and ym:
        day = int(dm.group(1))
        month = _MONTHS.get(dm.group(2).lower())
        year = int(ym.group(1))
        if month and 1 <= day <= 31:
            return f"{year:04d}-{month:02d}-{day:02d}"
    return None


def _extract_circular_no(page1_text: str) -> Optional[str]:
    """
    Two-stage circular number extraction from Page 1 header (excluding Ref: body lines):
    1. Capture up to academic year + raw trailing serial token up to hard boundaries.
    2. Normalize OCR digit lookalikes and strip spaces/newlines before validating digits.
    """
    lines = page1_text.splitlines()
    header_lines = []
    for line in lines[:25]:
        if re.match(r"^\s*Ref(?:erence)?\s*[:\-]", line, re.IGNORECASE):
            continue
        header_lines.append(line)
    header_text = "\n".join(header_lines)

    # Stage 1 + 2: Academic-year-anchored capture-then-normalize
    ym = _VTU_WITH_YEAR_RE.search(header_text)
    if ym:
        prefix = _normalize_circular_no(ym.group(1))
        if prefix:
            serial = _normalize_serial_token(ym.group(2) or "")
            if serial:
                return f"{prefix}/{serial}"
            # Fall through if no serial was matched (e.g. missing-slash 2026-2027380)

    # Unwrap line-broken VTU reference numbers ONLY when incomplete (ends with / or /-partial-year)
    # and the next line is not a date or heading.
    header_text = re.sub(
        r"(VTU[^\n]{0,80}?(?:/[\d ]{0,5}|-))\s*\n\s*"
        r"(?!(?:Date|Dated|Dt|Sub|Subject|Ref|Reference|To|CIRCULAR|NOTIFICATION)\b)"
        r"(?!\d{1,2}(?:\s+\d)?\s+(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\b)"
        r"([A-Za-z0-9()._-]+(?:/[A-Za-z0-9()._-]+)*)",
        lambda m: m.group(1) + m.group(2),
        header_text,
        flags=re.IGNORECASE,
    )

    for pattern in (_CIRCULAR_RE, _REFNO_FALLBACK_RE):
        m = pattern.search(header_text)
        if m:
            norm = _normalize_circular_no(m.group(1))
            if norm:
                return norm
    return None


def _extract_subject(page1_text: str) -> Optional[str]:
    """Extract the Sub: / Subject: line cleanly from Page 1."""
    m = re.search(
        r"(?:^|\n)\s*Sub(?:ject)?\s*[:\-]\s*(.+?)"
        r"(?=\n\s*(?:Ref(?:erence)?\s*[:\-]|With\s+reference|In\s+continuation|"
        r"Sir|Madam|1\.|CIRCULAR|NOTIFICATION)|\n\s*\n|$)",
        page1_text,
        re.IGNORECASE | re.DOTALL,
    )
    if not m:
        return None
    subj = re.sub(r"\s+", " ", m.group(1)).strip(" :-")
    return subj if subj else None


def _extract_refs(page1_text: str, primary_circular: Optional[str]) -> List[str]:
    """Extract any referenced earlier circular numbers from Ref: lines."""
    refs: List[str] = []
    ref_blocks = re.findall(
        r"(?:^|\n)\s*Ref(?:erence)?\s*[:\-]\s*(.+?)(?=\n\s*\n|\n\s*[A-Z][a-z]+\s*:|$)",
        page1_text,
        re.IGNORECASE | re.DOTALL,
    )
    for block in ref_blocks:
        for m in _CIRCULAR_RE.finditer(block):
            norm = _normalize_circular_no(m.group(1))
            if norm and norm != primary_circular and norm not in refs:
                refs.append(norm)
    return refs


def extract_metadata(pages: Union[List[Dict[str, Any]], str]) -> Dict[str, Any]:
    """
    Parse VTU circular metadata from extracted document pages or raw text.

    Args:
        pages: List of page dicts from `parse_pdf`, or a raw Page 1 string.

    Returns:
        {
            "circular_no": str | None,
            "date": str | None,       # ISO YYYY-MM-DD
            "subject": str | None,
            "refs": list[str],
            "linked_to": str | None,
        }
    """
    if isinstance(pages, str):
        page1_text = pages
    elif pages:
        page1_text = pages[0].get("text", "") or ""
    else:
        page1_text = ""

    if not page1_text.strip():
        return {
            "circular_no": None,
            "date": None,
            "subject": None,
            "refs": [],
            "linked_to": None,
        }

    circular_no = _extract_circular_no(page1_text)
    date = _extract_issue_date(page1_text)
    subject = _extract_subject(page1_text)
    refs = _extract_refs(page1_text, circular_no)
    linked_to = refs[0] if refs else None

    return {
        "circular_no": circular_no,
        "date": date,
        "subject": subject,
        "refs": refs,
        "linked_to": linked_to,
    }
