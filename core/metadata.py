"""
Module: core/metadata.py
Owner: P1 (parsing/OCR/metadata/chunking)

Purpose:
Extract structured metadata from parsed circulars such as circular number,
issue date, subject, and referenced circular numbers.
"""
from __future__ import annotations

import re
from pathlib import Path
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

_DATE_OCR_MAP = str.maketrans({
    "O": "0", "o": "0",
    "Q": "0", "q": "0", "D": "0",
    "I": "1", "l": "1", "L": "1", "|": "1", "!": "1",
    "Z": "2", "z": "2",
    "S": "5", "s": "5",
    "G": "6", "b": "6",
    "B": "8",
})

_SERIAL_OCR_MAP = str.maketrans({
    "S": "5",
    "O": "0",
})

_VTU_WITH_YEAR_RE = re.compile(
    r"(?:Ref\.?\s*(?:No\.?)?[\s/:.-]*|No\.?[\s/:.-]*)?"
    r"(VTU\s*/\s*(?:[^\n/]+/){1,6}?20\d{2}-(?:20\d{2}|\d{2}))"
    r"(?:\s*/([^\n]*))?",
    re.IGNORECASE,
)


def _normalize_serial_token(raw_tail: Optional[str]) -> Optional[str]:
    """
    Validate and normalize a trailing circular serial token.
    - Must be ONE run of digits (plus capital S->5, O->0) and spaces on the same line.
    - Must contain at least one real digit (0-9) as read (e.g. "SO" -> None, "33S" -> "335").
    - Must be 1 to 5 digits after joining spaces.
    - Rejects any other letter, symbol, slash, or line break.
    """
    if raw_tail is None:
        return None
    # Stop only before a separated Date/Dated/Dt label on the same line (not attached text like 1643Datei)
    token = re.split(r"\s+(?=(?:Date|Dated|Dt\.?)\b)", raw_tail, maxsplit=1, flags=re.IGNORECASE)[0]
    token = token.strip()
    if not token or "/" in token:
        return None
    if not re.fullmatch(r"[0-9SO ]+", token):
        return None
    if not re.search(r"[0-9]", token):
        return None
    compact = re.sub(r" +", "", token).translate(_SERIAL_OCR_MAP)
    if 1 <= len(compact) <= 5 and compact.isdigit():
        return compact
    return None


def _normalize_circular_no(raw: str) -> Optional[str]:
    """Normalize OCR whitespace around slashes in a VTU circular prefix."""
    val = re.sub(r"\s*/\s*", "/", raw).strip(" .,:;/")
    val = re.sub(r"/{2,}", "/", val)
    val = re.sub(r"^vtu/", "VTU/", val, flags=re.IGNORECASE)
    if not val or "http" in val.lower() or re.match(r"^\d{1,2}/\d{1,2}/\d{2,4}$", val):
        return None
    return val


def _normalize_date_text(chunk: str) -> str:
    """Normalize OCR lookalikes, spaced digits, and split day/month line breaks in date text."""
    cleaned = re.sub(
        r"\b([0-9OoQqDIl]{1,2})([./-])([0-9OoQqDIl]{1,2})\2([2Z][0O][2Z][0-9OIl])\b",
        lambda m: (
            m.group(1).translate(_DATE_OCR_MAP)
            + m.group(2)
            + m.group(3).translate(_DATE_OCR_MAP)
            + m.group(2)
            + m.group(4).translate(_DATE_OCR_MAP)
        ),
        chunk,
    )
    cleaned = re.sub(
        r"\b([0-9OoQqDIl]{1,2})(?=(?:st|nd|rd|th)?[.\s,]+[A-Za-z]{3,9}\b)",
        lambda m: m.group(1).translate(_DATE_OCR_MAP),
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\b[2Z][0O][2Z][0-9OIl]\b",
        lambda m: m.group(0).translate(_DATE_OCR_MAP),
        cleaned,
    )
    # Collapse day on one line and "MON YYYY" on the next line (e.g. "10\nAUG 2026" -> "10 AUG 2026")
    cleaned = re.sub(
        r"\b(\d{1,2})(?:st|nd|rd|th)?\s*\n\s*([A-Za-z]{3,9}[.\s,]+20\d{2})\b",
        r"\1 \2",
        cleaned,
        flags=re.IGNORECASE,
    )
    # Collapse spaced single digits before month/year (e.g. "2 2 AUG 2026" -> "22 AUG 2026", "- 4 NOV" -> "4 NOV")
    cleaned = re.sub(r"(?<!\d)(\d)\s+(\d)\s+(?=[A-Za-z]{3,9}\b)", r"\1\2 ", cleaned)
    cleaned = re.sub(r"(?:^|[:\-\s])[-]\s*(\d{1,2}\s+[A-Za-z]{3,9})", r" \1", cleaned)
    return cleaned


def _find_all_dates_in_chunk(chunk: str) -> List[str]:
    """Return all complete ISO YYYY-MM-DD dates found in chunk (order preserved, deduped)."""
    cleaned = _normalize_date_text(chunk)
    hits: List[Tuple[int, str]] = []

    # DD.MM.YYYY | DD-MM-YYYY | DD/MM/YYYY | DD-MM-YY
    for m in re.finditer(r"\b(\d{1,2})[./-](\d{1,2})[./-](\d{2,4})\b", cleaned):
        day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if year < 100:
            year += 2000
        if 1 <= month <= 12 and 1 <= day <= 31 and 2020 <= year <= 2030:
            hits.append((m.start(), f"{year:04d}-{month:02d}-{day:02d}"))

    # DD Month YYYY (e.g., 18 AUG 2026, 10.AUG 2026, 18th August, 2026)
    for m in re.finditer(
        r"\b(\d{1,2})(?:st|nd|rd|th)?[.\s,]+([A-Za-z]{3,9})[.\s,]+(20\d{2})\b",
        cleaned,
        re.IGNORECASE,
    ):
        day = int(m.group(1))
        month = _MONTHS.get(m.group(2).lower())
        year = int(m.group(3))
        if month and 1 <= day <= 31 and 2020 <= year <= 2030:
            hits.append((m.start(), f"{year:04d}-{month:02d}-{day:02d}"))

    # Month DD, YYYY (e.g., AUG 18, 2026)
    for m in re.finditer(
        r"\b([A-Za-z]{3,9})[.\s,]+(\d{1,2})(?:st|nd|rd|th)?[.\s,]+(20\d{2})\b",
        cleaned,
        re.IGNORECASE,
    ):
        month = _MONTHS.get(m.group(1).lower())
        day = int(m.group(2))
        year = int(m.group(3))
        if month and 1 <= day <= 31 and 2020 <= year <= 2030:
            hits.append((m.start(), f"{year:04d}-{month:02d}-{day:02d}"))

    hits.sort(key=lambda x: x[0])
    seen = set()
    ordered: List[str] = []
    for _, iso in hits:
        if iso not in seen:
            seen.add(iso)
            ordered.append(iso)
    return ordered


def _parse_date_from_chunk(chunk: str) -> Optional[str]:
    """Parse a single date string into ISO YYYY-MM-DD, or return None."""
    dates = _find_all_dates_in_chunk(chunk)
    return dates[0] if dates else None


_REF_LINE_RE = re.compile(
    r"^\s*(?:Ref(?:erence)?\s*(?:[:\-]|\.(?!\s*No))|(?:\d+\.|[•\-])\s*.*\b(?:Notification|Resolution|Letter|Approval)\b)",
    re.IGNORECASE,
)


def _is_ref_date_line(line: str) -> bool:
    """Return True if a line is a reference to another document (not the circular's own Ref. No.)."""
    if re.match(r"^\s*Ref(?:erence)?\s*[:\-]", line, re.IGNORECASE):
        return True
    if re.search(r"\bNotification\s+No\b", line, re.IGNORECASE):
        return True
    if "vtu/" in line.lower() and re.search(r"VTU/.*?\b(?:dated|dtd|dt\s*:)", line, re.IGNORECASE):
        return True
    return False


def _mask_vtu_number(line: str) -> str:
    """Mask the circular's own VTU/... number so academic years/serials don't count as dates."""
    return re.sub(r"(?:Ref\.?\s*No\.?\s*)?VTU/[^\n]*", " ", line, flags=re.IGNORECASE)


def _extract_issue_date(page1_text: str, file_name: Optional[str] = None) -> Optional[str]:
    """
    Extract the circular issue date from Page 1 ONLY when a Date:/DATE:/Dated:/Dt:
    label is found. Searches a window from 2 lines above the label to 4 lines below it,
    stopping at Sub/Subject/Reference/numbered-reference lines and ignoring reference
    lines to other documents. Accepts only if EXACTLY ONE day, ONE month, and ONE
    year are found in the window. Never uses the file name.
    """
    raw_lines = page1_text.splitlines()[:25]
    stop_re = re.compile(
        r"^\s*(?:Sub(?:ject)?\b\s*[:\-]?|Reference\b|\d+[.)]\s+(?!(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b))",
        re.IGNORECASE,
    )
    label_re = re.compile(r"\b(?:Date|Dated|Dt)\s*[:\-]?", re.IGNORECASE)

    # Bound the header block at the first Sub/Subject/Reference/numbered-reference/Ref:-list line
    header_lines: List[str] = []
    for idx, ln in enumerate(raw_lines):
        if stop_re.match(ln):
            break
        if re.match(r"^\s*Ref\s*:\s*(?:\d+[.)]|$)", ln, re.IGNORECASE):
            if re.match(r"^\s*Ref\s*:\s*\d+[.)]", ln, re.IGNORECASE):
                break
            if idx + 1 < len(raw_lines) and re.match(r"^\s*\d", raw_lines[idx + 1]):
                break
        header_lines.append(ln)

    for idx, line in enumerate(header_lines):
        if _is_ref_date_line(line):
            continue
        if not label_re.search(line):
            continue

        win_lines = []
        for j in range(max(0, idx - 2), min(len(header_lines), idx + 5)):
            wln = header_lines[j]
            if _is_ref_date_line(wln):
                continue
            win_lines.append(_mask_vtu_number(wln))

        window_text = _normalize_date_text("\n".join(win_lines))

        # 1) Check complete dates (day + month + year) in the window
        complete_dates = _find_all_dates_in_chunk(window_text)
        if complete_dates:
            return complete_dates[0] if len(complete_dates) == 1 else None

        # 2) Check split (day + month) and standalone (year) in the window
        dm_matches = set()
        for m in re.finditer(r"\b(\d{1,2})(?:st|nd|rd|th)?[.\s,]+([A-Za-z]{3,9})\b", window_text, re.IGNORECASE):
            d = int(m.group(1))
            mo = _MONTHS.get(m.group(2).lower())
            if mo and 1 <= d <= 31:
                dm_matches.add((d, mo))
        for m in re.finditer(r"\b([A-Za-z]{3,9})[.\s,]+(\d{1,2})(?:st|nd|rd|th)?\b", window_text, re.IGNORECASE):
            mo = _MONTHS.get(m.group(1).lower())
            d = int(m.group(2))
            if mo and 1 <= d <= 31:
                dm_matches.add((d, mo))

        year_matches = {
            int(m.group(1))
            for m in re.finditer(r"(?<!\d[-/])\b(202[0-9])\b(?![-/]\d)", window_text)
        }

        if len(dm_matches) == 1 and len(year_matches) == 1:
            day, month = next(iter(dm_matches))
            year = next(iter(year_matches))
            return f"{year:04d}-{month:02d}-{day:02d}"

        return None

    return None


def _extract_circular_and_prefix(
    page1_text: str, file_name: Optional[str] = None
) -> Tuple[Optional[str], Optional[str]]:
    """
    Extract (circular_no, number_prefix) from the Page 1 header block only.
    - number_prefix is set whenever a VTU/ line with a valid academic year is found
      in the header block (trailing slashes removed), whether or not the serial was accepted.
    - circular_no is None whenever the serial is rejected or fails the filename year check.
    """
    raw_lines = page1_text.splitlines()[:25]
    header_indexed: List[Tuple[int, str]] = []
    for idx, line in enumerate(raw_lines):
        if re.match(r"^\s*(?:Sub(?:ject)?\s*[:\-]|Reference\b)", line, re.IGNORECASE):
            break
        if re.match(r"^\s*Ref\s*:\s*(?:\d+[.)]|$)", line, re.IGNORECASE):
            if re.match(r"^\s*Ref\s*:\s*\d+[.)]", line, re.IGNORECASE):
                break
            if idx + 1 < len(raw_lines) and re.match(r"^\s*\d", raw_lines[idx + 1]):
                break
        if "vtu/" in line.lower() and re.search(r"VTU/.*?\b(?:dated|dtd|dt\s*:)", line, re.IGNORECASE):
            continue
        header_indexed.append((idx, line))

    labelled_vtu = [
        (idx, ln) for idx, ln in header_indexed
        if re.match(r"^\s*Ref\.?\s*(?:No\.?)?\s*[:/.\-]?\s*VTU/", ln, re.IGNORECASE)
    ]
    labelled_set = {idx for idx, _ in labelled_vtu}
    unlabelled_vtu = [
        (idx, ln) for idx, ln in header_indexed
        if "vtu/" in ln.lower() and idx not in labelled_set
    ]

    for line_idx, line in labelled_vtu + unlabelled_vtu:
        ym = _VTU_WITH_YEAR_RE.search(line)
        if not ym:
            continue
        prefix = _normalize_circular_no(ym.group(1))
        if not prefix:
            continue
        year_seg = prefix.split("/")[-1]
        m_yr = re.fullmatch(r"(20\d{2})-(\d{2,4})", year_seg)
        if not m_yr:
            continue
        start_year = int(m_yr.group(1))
        end_raw = m_yr.group(2)
        end_year = int(end_raw) if len(end_raw) == 4 else (start_year // 100) * 100 + int(end_raw)
        if end_year != start_year + 1:
            continue

        # Year check against filename prefix (YYYY in YYYY-MM_...pdf)
        if file_name:
            f_match = re.match(r"^(20\d{2})(?!\d)", Path(file_name).name)
            if f_match:
                file_year = int(f_match.group(1))
                if not (start_year <= file_year <= end_year):
                    return None, prefix

        serial = _normalize_serial_token(ym.group(2))
        if serial:
            # Reject if the next non-empty line is only 1 to 3 digits (serial may continue on next line),
            # unless the line after it begins with a month name/abbreviation (the digits are the date's day).
            next_pair = next(
                ((k, ln.strip()) for k, ln in enumerate(raw_lines[line_idx + 1:], start=line_idx + 1) if ln.strip()),
                None,
            )
            if next_pair is not None:
                next_idx, next_non_empty = next_pair
                if re.fullmatch(r"[\d\s]+", next_non_empty):
                    compact_next = re.sub(r"\s+", "", next_non_empty)
                    if re.fullmatch(r"\d{1,3}", compact_next):
                        after_line = next((ln.strip() for ln in raw_lines[next_idx + 1:] if ln.strip()), "")
                        if not re.match(
                            r"^(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
                            after_line,
                            re.IGNORECASE,
                        ):
                            return None, prefix
            return f"{prefix}/{serial}", prefix
        return None, prefix

    return None, None


def _extract_circular_no(page1_text: str, file_name: Optional[str] = None) -> Optional[str]:
    """Return circular_no only from _extract_circular_and_prefix."""
    circular_no, _ = _extract_circular_and_prefix(page1_text, file_name=file_name)
    return circular_no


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


def extract_metadata(
    pages: Union[List[Dict[str, Any]], str],
    file_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Parse VTU circular metadata from extracted document pages or raw text.

    Args:
        pages: List of page dicts from `parse_pdf`, or a raw Page 1 string.
        file_name: Optional PDF file name (used only as a fallback guard when the Date: label is missing).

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
        resolved_file = file_name
    elif pages:
        page1_text = pages[0].get("text", "") or ""
        resolved_file = file_name or pages[0].get("file")
    else:
        page1_text = ""
        resolved_file = file_name

    if not page1_text.strip():
        return {
            "circular_no": None,
            "number_prefix": None,
            "date": None,
            "subject": None,
            "refs": [],
            "linked_to": None,
        }

    circular_no, number_prefix = _extract_circular_and_prefix(page1_text, file_name=resolved_file)
    date = _extract_issue_date(page1_text, file_name=resolved_file)
    subject = _extract_subject(page1_text)
    refs = _extract_refs(page1_text, circular_no)
    linked_to = refs[0] if refs else None

    return {
        "circular_no": circular_no,
        "number_prefix": number_prefix,
        "date": date,
        "subject": subject,
        "refs": refs,
        "linked_to": linked_to,
    }
