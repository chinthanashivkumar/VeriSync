"""
Module: core/verifier.py
Owner: P3 (LLM/claims/verifier)

Purpose:
Compare extracted claims against retrieved circular evidence clauses to verify consistency.
"""
from __future__ import annotations

from datetime import datetime
import json
import logging
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from core.claim_extractor import (
    _COMMENCEMENT_DATE_RE,
    _DEADLINE_DATE_RE,
    _EVENT_KEYWORDS,
    _MESSAGE_DATE_RE,
    _OLD_DATE_RE,
    _REF_NO_LABEL_RE,
    _REVISED_EXAM_DATE_RE,
    _extract_explicit_issue_dates,
    _normalize_iso_date,
)
from core.llm import chat_json

logger = logging.getLogger(__name__)

VALID_RESULTS = {"supports", "contradicts", "not_found"}
MAX_VERIFY_HITS = 2
MAX_HIT_TEXT_CHARS = 450

_SYSTEM_PROMPT = """Verify the VTU claim using ONLY "hits". Output one compact valid JSON object: {"result":"supports"|"contradicts"|"not_found","hit_index":int|null}
Rules:
- Strict RFC 8259 JSON, no prose. Never use outside knowledge.
- "supports": a hit directly confirms event, exam, dates, and circular_no (if claimed).
- "contradicts": a hit conflicts (different date, opposite status, conflicting circular).
- "not_found": unrelated or insufficient."""


def _not_found_result() -> Dict[str, Any]:
    """Return the standard not_found verification payload."""
    return {
        "result": "not_found",
        "circular_no": None,
        "file": None,
        "page": None,
        "clause": None,
    }


def _has_claim_content(claim: Any) -> bool:
    """Return True if claim is a dict with at least one non-empty claim field."""
    if not isinstance(claim, dict):
        return False
    return any(
        k != "is_negated" and v is not None and str(v).strip() != ""
        for k, v in claim.items()
    )


def _normalize_ws(text: str) -> str:
    """Collapse runs of whitespace for substring grounding checks."""
    return re.sub(r"\s+", " ", text).strip()


_CLAUSE_COORD_SPLIT_LEFT_RE = re.compile(
    r"\b(?:postpon(?:ed|ement|ing)|reschedul(?:ed|e|ing)|prepon(?:ed|ement)|"
    r"defer(?:red|ral)|shift(?:ed|ing)|cancell?(?:ed|ation|ing)|"
    r"timetable|time\s+table|publish(?:ed)?|notif(?:ied|ication)|"
    r"unchanged|retained|scheduled|held|conducted)\b",
    re.IGNORECASE,
)

_CLAUSE_COORD_SPLIT_RE = re.compile(
    r"\s+(?:and|while|whereas)\s+(?="
    r"(?:(?:1st|2nd|3rd|[4-8]th|first|second|third|fourth|fifth|sixth|seventh|eighth|"
    r"VIII|VII|VI|IV|III|II|I|V)\s*(?:sem(?:ester)?s?)|"
    r"all\s+other|other\s+(?:sem(?:ester)?s?|exam(?:ination)?s?)|"
    r"b\.?\s*e\.?|b\.?\s*tech|btech|b\.?\s*arch|barch|b\.?\s*sc|bsc|"
    r"b\.?\s*plan|bplan|b\.?\s*pharm(?:a)?|bpharm(?:a)?|b\.?\s*voc|bvoc|"
    r"m\.?\s*tech|mtech|m\.?\s*arch|march|m\.?\s*sc|msc|"
    r"m\.?\s*pharm(?:a)?|mpharm(?:a)?|pharm\.?\s*d|pharmd|"
    r"mba|mca|bba|bca|ph\.?\s*d|phd|diploma|"
    r"revaluation|practical|supplementary|backlog)"
    r")",
    re.IGNORECASE,
)


def _split_clauses(text: Any) -> List[str]:
    """Split hit text into clause-level segments while preserving single-programme context."""
    raw_lines = [
        _normalize_ws(line)
        for line in str(text or "").splitlines()
        if line.strip()
    ]
    clauses: List[str] = []
    for line in raw_lines:
        for part in re.split(
            r"(?<!B\.E)(?<!B\.e)(?<!Ph\.D)(?<!ph\.d)(?<!No)(?<!no)(?<!Ref)(?<!ref)(?<=[.!?;:])\s+",
            line,
        ):
            cleaned = part.strip()
            if not cleaned:
                continue
            parts = _CLAUSE_COORD_SPLIT_RE.split(cleaned)
            if len(parts) <= 1:
                clauses.append(cleaned)
                continue
            acc = parts[0].strip()
            for nxt in parts[1:]:
                nxt_clean = nxt.strip()
                if not nxt_clean:
                    continue
                if _CLAUSE_COORD_SPLIT_LEFT_RE.search(acc):
                    if acc:
                        clauses.append(acc)
                    acc = nxt_clean
                else:
                    acc = f"{acc} and {nxt_clean}".strip()
            if acc:
                clauses.append(acc)
    return clauses


def _claim_search_tokens(claim: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """Return (specific_tokens, generic_tokens) to score relevant evidence clauses."""
    specific: List[str] = []
    generic: List[str] = []
    generic_words = {"vtu", "exam", "exams", "examination", "examinations", "sem", "semester"}

    for k in ("circular_no", "exam", "event", "new_date", "notice_date", "issuer"):
        val = claim.get(k)
        if not val or isinstance(val, bool):
            continue
        text = str(val).lower()
        for part in re.findall(r"[a-z0-9]{2,}", text):
            is_generic = (
                part in generic_words
                or (k == "issuer")
                or (k in {"new_date", "notice_date"} and len(part) == 4 and part.startswith("20"))
            )
            target = generic if is_generic else specific
            if part not in target:
                target.append(part)
            if not is_generic and part.isalpha() and len(part) >= 6:
                stem = part[:5]
                if stem not in specific:
                    specific.append(stem)
    return specific, generic


_STRONG_EVIDENCE_CUE_RE = re.compile(
    r"\b(?:"
    r"corrigendum|addendum|erratum|amendment|modified|"
    r"not|never|no|except|excluding|save\s+for|other\s+than|subject\s+to|notwithstanding|"
    r"however|whereas|instead|unchanged|unaltered|unmodified|intact|retained|"
    r"as\s+scheduled|as\s+per\s+schedule|false|fake|rumou?r|"
    r"rejected|turned\s+down|not\s+approv\w*|called\s+off|"
    r"withdrawn|revok\w*|supersed\w*|cancell?\w*|"
    r"without\s+(?:any\s+)?(?:postponement|cancellation|rescheduling|change)"
    r")\b",
    re.IGNORECASE,
)

_EVIDENCE_CUE_RE = re.compile(
    r"\b(?:"
    r"originally\s+scheduled|earlier\s+scheduled|previously\s+scheduled|under\s+review|"
    r"postpon\w*|reschedul\w*|prepon\w*|defer\w*|shift\w*|revis\w*"
    r")\b"
    r"|(?<!\d)\d{1,2}[./-]\d{1,2}[./-]\d{2,4}(?!\d)"
    r"|(?<!\d)\d{4}[./-]\d{1,2}[./-]\d{1,2}(?!\d)",
    re.IGNORECASE,
)

_CIRC_TOKEN_IN_SEG_RE = re.compile(r"\b[A-Za-z0-9()_.-]+/[A-Za-z0-9()_./-]+\b")
_OCR_TRANSITION_SPLIT_RE = re.compile(
    r"\s+(?=(?:Corrigendum|Addendum|Erratum|However|Except|Notwithstanding|"
    r"Note\s*:|Important\s*:|\d{1,2}\s+\d{2}[A-Z]{2,4}\d{2,3}\b))",
    re.IGNORECASE,
)


def _split_long_segment(segment: str, target_chars: int = 125) -> List[str]:
    """Split a long single-line OCR segment cleanly at punctuation, cues, or word boundaries."""
    parts = [
        sub.strip()
        for p in re.split(r"(?<=[,;:])\s+", segment)
        if p.strip()
        for sub in _OCR_TRANSITION_SPLIT_RE.split(p)
        if sub.strip()
    ]
    if not parts:
        parts = [segment]

    chunks: List[str] = []
    for part in parts:
        if len(part) <= target_chars:
            chunks.append(part)
            continue
        words = part.split()
        cur = ""
        for word in words:
            cand = f"{cur} {word}".strip() if cur else word
            if cur and len(cand) > target_chars:
                chunks.append(cur)
                cur = word
            else:
                cur = cand
        if cur:
            chunks.append(cur)
    return chunks


def _compact_hit_text_with_meta(
    text: Any, claim: Dict[str, Any], max_chars: int = MAX_HIT_TEXT_CHARS
) -> Tuple[str, bool]:
    """Compact long hit text and report whether any cue- or date-bearing relevant segment was dropped."""
    raw_lines = [
        _normalize_ws(line)
        for line in str(text or "").splitlines()
        if line.strip()
    ]
    normalized = " ".join(raw_lines)
    if len(normalized) <= max_chars:
        return normalized, False

    segments: List[str] = []
    for line in raw_lines:
        for part in re.split(r"(?<=[.!?])\s+|(?<=;)\s+", line):
            part = part.strip()
            if not part:
                continue
            if len(part) > 140 or _OCR_TRANSITION_SPLIT_RE.search(part):
                segments.extend(_split_long_segment(part))
            else:
                segments.append(part)
    if len(segments) <= 1:
        return normalized[:max_chars].rstrip(), True

    specific_tokens, generic_tokens = _claim_search_tokens(claim)
    scored = []
    for idx, seg in enumerate(segments):
        seg_low = seg.lower()
        score = sum(3 for tok in specific_tokens if tok in seg_low)
        score += min(2, sum(1 for tok in generic_tokens if tok in seg_low))
        if _STRONG_EVIDENCE_CUE_RE.search(seg_low):
            score += 6
        if _EVIDENCE_CUE_RE.search(seg_low):
            score += 3
        if _CIRC_TOKEN_IN_SEG_RE.search(seg):
            score += 2
        scored.append((idx, score, seg))

    if len(segments[0]) > 95:
        header_seg = segments[0][:95].rsplit(" ", 1)[0].rstrip() or segments[0][:95].rstrip()
    else:
        header_seg = segments[0]
    chosen_map: Dict[int, str] = {0: header_seg}
    total_len = len(header_seg)

    ranked = sorted(scored[1:], key=lambda item: (-item[1], item[0]))
    if ranked:
        best_idx = ranked[0][0]
        candidate_indices = [idx for idx, score, _ in ranked if score >= 3]
        for neighbor in (best_idx + 1, best_idx - 1):
            if 1 <= neighbor < len(segments) and neighbor not in candidate_indices:
                candidate_indices.append(neighbor)
        for idx, _score, _seg in ranked:
            if idx not in candidate_indices:
                candidate_indices.append(idx)

        for idx in candidate_indices:
            seg = segments[idx]
            if idx in chosen_map:
                continue
            if total_len + 1 + len(seg) <= max_chars:
                chosen_map[idx] = seg
                total_len += 1 + len(seg)

    kept = " ".join(chosen_map[i] for i in sorted(chosen_map))
    if len(kept) > max_chars:
        kept = kept[:max_chars].rstrip()

    kept_dates = {
        iso
        for m in _MESSAGE_DATE_RE.finditer(kept)
        if (iso := _normalize_iso_date(m.group(0))) is not None
    }
    claim_exam = claim.get("exam") if isinstance(claim, dict) else None
    omitted_important = False
    for idx, _score, seg in scored:
        if idx in chosen_map and len(chosen_map[idx]) == len(seg):
            continue
        dropped_text = seg[len(chosen_map[idx]):].strip() if idx in chosen_map else seg
        if not dropped_text:
            continue
        if _OTHER_EXAMS_CLAUSE_RE.search(dropped_text) or (
            claim_exam and _exams_conflict(claim_exam, dropped_text)
        ):
            continue
        seg_dates = {
            iso
            for m in _MESSAGE_DATE_RE.finditer(dropped_text)
            if (iso := _normalize_iso_date(m.group(0))) is not None
        }
        has_unkept_date = bool(seg_dates - kept_dates)
        cue_check_text = _REF_NO_LABEL_RE.sub(" ", dropped_text)
        has_important_cue = bool(
            _STRONG_EVIDENCE_CUE_RE.search(cue_check_text)
            or _AMBIGUOUS_CLAUSE_RE.search(cue_check_text)
            or _SEMANTIC_CONTRADICTION_CUE_RE.search(cue_check_text)
        )
        if has_unkept_date or has_important_cue:
            omitted_important = True
            break

    return kept, omitted_important


def _compact_hit_text(
    text: Any, claim: Dict[str, Any], max_chars: int = MAX_HIT_TEXT_CHARS
) -> str:
    """Keep concise verbatim segments matching claim keywords and cues when hit text is long."""
    compacted, _ = _compact_hit_text_with_meta(text, claim, max_chars=max_chars)
    return compacted


_CONTINUATION_CUE_RE = re.compile(
    r"\b(?:remain(?:s)?\s+(?:unchanged|unaltered|unmodified|intact)|"
    r"(?:held|conducted)\s+as\s+scheduled|as\s+per\s+schedule|"
    r"no\s+change\s+in\s+(?:the\s+)?(?:exam(?:ination)?\s+)?(?:schedule|dates?)|"
    r"dates?\s+(?:are|is|stand|remain)\s+retained|"
    r"(?:explicitly\s+)?retained(?:\s+as\s+(?:originally\s+)?scheduled)?|"
    r"not\s+(?:postponed|cancelled|rescheduled)|no\s+(?:postponement|cancellation)|"
    r"(?:postponement|rescheduling)\s+(?:order\s+|request\s+|proposal\s+)?(?:is\s+|stands\s+)?(?:withdrawn|revoked|cancelled|rejected|not\s+approved))\b",
    re.IGNORECASE,
)

_OTHER_EXAMS_CLAUSE_RE = re.compile(
    r"\b(?:all\s+other|other|remaining|rest\s+of(?:\s+the)?)\s+"
    r"(?:sem(?:ester)?s?|exam(?:ination)?s?|papers?|courses?|program(?:me)?s?)\b",
    re.IGNORECASE,
)

_NON_SCHEDULE_UNCHANGED_RE = re.compile(
    r"\b(?:timings?|time|venue|venues|centres?|centers?|fees?|instructions?|"
    r"syllabus|rules?|pattern)\b[^.\n;]{0,40}\b(?:remain(?:s)?\s+unchanged|as\s+scheduled)\b",
    re.IGNORECASE,
)

_AMBIGUOUS_CLAUSE_RE = re.compile(
    r"\b(?:under\s+review|under\s+consideration|yet\s+to\s+be\s+decided|"
    r"will\s+be\s+(?:notified|announced|intimated|decided)|"
    r"to\s+be\s+(?:announced|notified|intimated|confirmed)|awaited|"
    r"pending(?:\s+(?:approval|ratification|confirmation|orders?))?|"
    r"awaiting\s+(?:approval|ratification|confirmation|orders?)|"
    r"subject\s+to(?:\s+approval)?|tentative|proposed|likely|may\s+(?:be|continue))\b",
    re.IGNORECASE,
)

_PENDING_QUALIFICATION_RE = re.compile(
    r"(?:postpon\w*|reschedul\w*|approval|ratification|confirmation|proposal|order)"
    r"[^.\n;]{0,35}\b(?:pending|subject\s+to|awaited|under\s+review|awaiting|tentative)\b",
    re.IGNORECASE,
)

_CANCELLATION_DENIED_PHRASE_RE = re.compile(
    r"\b(?:cancell?(?:ed|ation)|withdrawal|revocation)\s+"
    r"(?:is\s+|was\s+|has\s+been\s+|stands\s+)?(?:not\s+true|denied|rejected|ruled\s+out|withdrawn|revoked|cancelled|false)\b"
    r"|\bnot\s+cancell?(?:ed|ation)\b",
    re.IGNORECASE,
)

_HISTORICAL_SUPERSEDED_RE = re.compile(
    r"\b(?:supersedes?\s+(?:the\s+)?(?:earlier|previous|prior)\s+(?:schedule|timetable|time\s+table|circular|order)"
    r"|(?:earlier|previous|prior)\s+(?:schedule|timetable|time\s+table|circular|order)\s+(?:is|stands)\s+superseded)\b",
    re.IGNORECASE,
)

_DEADLINE_CLAUSE_RE = re.compile(
    r"\b(?:revaluation|challenge\s+valuation|fee(?:\s+payment)?|fine|"
    r"hall\s*ticket|admission\s*ticket|application\s+form|last\s+date|deadline)\b",
    re.IGNORECASE,
)

_REVISED_TIMETABLE_CUE_RE = re.compile(
    r"\b(?:revised|postpon(?:ed|ement|ing)|reschedul(?:ed|e|ing)|"
    r"prepon(?:ed|ement)|defer(?:red|ral)|shift(?:ed|ing))\b",
    re.IGNORECASE,
)

_NEGATED_CANCELLATION_RE = re.compile(
    r"\b(?:not|never|no|without)\s+(?:\w+\s+){0,2}cancell?(?:ed|ation|ing)\b",
    re.IGNORECASE,
)

_SEM_TOKEN_MAP = {
    "1st": "1",
    "first": "1",
    "i": "1",
    "2nd": "2",
    "second": "2",
    "ii": "2",
    "3rd": "3",
    "third": "3",
    "iii": "3",
    "4th": "4",
    "fourth": "4",
    "iv": "4",
    "5th": "5",
    "fifth": "5",
    "v": "5",
    "6th": "6",
    "sixth": "6",
    "vi": "6",
    "7th": "7",
    "seventh": "7",
    "vii": "7",
    "8th": "8",
    "eighth": "8",
    "viii": "8",
}

_SEM_ORD_PATTERN = (
    r"(?:1st|2nd|3rd|[4-8]th|first|second|third|fourth|fifth|sixth|seventh|eighth|"
    r"VIII|VII|VI|IV|III|II|I|V)"
)

_SEM_GROUP_BEFORE_RE = re.compile(
    rf"\b({_SEM_ORD_PATTERN}(?:\s*(?:/|&|,|\band\b|\bto\b|-)\s*{_SEM_ORD_PATTERN})*)"
    rf"\s*sem(?:ester)?s?\b",
    re.IGNORECASE,
)

_SEM_AFTER_RE = re.compile(
    rf"\bsem(?:ester)?s?\s+({_SEM_ORD_PATTERN})\b",
    re.IGNORECASE,
)

_SEM_RANGE_RE = re.compile(
    rf"\b({_SEM_ORD_PATTERN})\s*(?:\bto\b|-)\s*({_SEM_ORD_PATTERN})\b",
    re.IGNORECASE,
)

_ALL_SEM_RE = re.compile(
    r"(?<!other\s)\ball\s+(?:engineering\s+|degree\s+)?sem(?:ester)?s?\b",
    re.IGNORECASE,
)

_DEGREE_IN_TEXT_RE = re.compile(
    r"\b(b\.?\s*e\.?|b\.?\s*tech|btech|b\.?\s*arch|barch|b\.?\s*sc|bsc|"
    r"b\.?\s*plan|bplan|b\.?\s*pharm(?:a)?|bpharm(?:a)?|b\.?\s*voc|bvoc|"
    r"m\.?\s*tech|mtech|m\.?\s*arch|march|m\.?\s*sc|msc|"
    r"m\.?\s*pharm(?:a)?|mpharm(?:a)?|pharm\.?\s*d|pharmd|"
    r"mba|mca|bba|bca|ph\.?\s*d|phd|diploma)\b",
    re.IGNORECASE,
)

_MODE_IN_TEXT_RE = re.compile(
    r"\b(practical|theory|revaluation|challenge\s+valuation|"
    r"supplementary|backlog|arrear|internal|cie|make[\s-]*up|regular)\b",
    re.IGNORECASE,
)

_SPECIALIZED_DEGREES = {
    "barch", "bsc", "bplan", "bpharm", "bvoc",
    "mtech", "march", "msc", "mpharm", "pharmd",
    "mba", "mca", "bba", "bca", "phd", "diploma",
}
_SPECIALIZED_MODES = {"revaluation", "practical", "supplementary", "internal", "makeup"}

_SCHEME_YEAR_RE = re.compile(r"\b(20\d{2})\s+scheme\b", re.IGNORECASE)
_BRANCH_NAME_RE = re.compile(
    r"\b(computer\s+science|information\s+science|mechanical|civil|"
    r"electrical|electronics(?:\s+and\s+communication)?|biotechnology|aerospace)\b",
    re.IGNORECASE,
)

_GENERIC_UNI_PREFIX_WORDS = {
    "the", "this", "that", "these", "those", "a", "an", "our", "your", "their", "its",
    "said", "same", "by", "of", "to", "for", "from", "in", "at", "with", "on", "under",
    "per", "as", "affiliated", "concerned", "respective", "autonomous", "deemed",
    "parent", "state", "technical", "technological", "candidates", "students",
    "registrar", "controller", "notice", "order",
}

_UNI_BEFORE_RE = re.compile(
    r"\b([A-Za-z]+(?:\s+[A-Za-z]+){0,3})\s+University\b",
    re.IGNORECASE,
)
_UNI_OF_RE = re.compile(
    r"\bUniversity\s+of\s+([A-Za-z]+(?:\s+[A-Za-z]+){0,2})\b",
    re.IGNORECASE,
)
_VTU_EXPLICIT_RE = re.compile(
    r"\bVTU\b|Visvesvaraya\s+Technological\s+University",
    re.IGNORECASE,
)
_KNOWN_OTHER_UNI_ABBR_RE = re.compile(
    r"\b(JNTU|JNTUH|JNTUK|RGPV|AKTU|GTU|KTU|BPUT|MUHS|SPPU|RTU)\b",
    re.IGNORECASE,
)


def _norm_circ(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or "")).lower().rstrip(".,;:")


def _circular_matches(claim_circ: Optional[str], hit: Dict[str, Any]) -> bool:
    if not claim_circ:
        return False
    norm_claim = _norm_circ(claim_circ)
    if not norm_claim:
        return False
    hit_circ = _norm_circ(hit.get("circular_no"))
    if hit_circ and norm_claim == hit_circ:
        return True
    return norm_claim in _norm_circ(hit.get("text"))


def _circular_conflicts(claim_circ: Optional[str], hit: Dict[str, Any]) -> bool:
    if not claim_circ:
        return False
    norm_claim = _norm_circ(claim_circ)
    hit_circ = _norm_circ(hit.get("circular_no"))
    if not norm_claim or not hit_circ:
        return False
    if norm_claim == hit_circ or norm_claim in _norm_circ(hit.get("text")):
        return False
    return True


def _extract_named_universities(text: Any) -> set[str]:
    """Extract canonical university identifiers, ignoring generic 'the University' phrases."""
    raw = str(text or "")
    unis: set[str] = set()
    if _VTU_EXPLICIT_RE.search(raw):
        unis.add("vtu")

    for abbr in _KNOWN_OTHER_UNI_ABBR_RE.finditer(raw):
        unis.add(abbr.group(1).lower())

    for match in _UNI_BEFORE_RE.finditer(raw):
        words = [w.lower() for w in match.group(1).split()]
        proper_tail: List[str] = []
        for w in reversed(words):
            if w in _GENERIC_UNI_PREFIX_WORDS:
                break
            proper_tail.append(w)
        if not proper_tail:
            continue
        phrase = " ".join(reversed(proper_tail))
        if "visvesvaraya" in phrase:
            unis.add("vtu")
        else:
            unis.add(f"{phrase} university")

    for match in _UNI_OF_RE.finditer(raw):
        tail = [w.lower() for w in match.group(1).split()]
        while tail and tail[-1] in _GENERIC_UNI_PREFIX_WORDS:
            tail.pop()
        if tail and tail[0] not in _GENERIC_UNI_PREFIX_WORDS and tail[0] not in {
            "engineering", "technology", "sciences", "examination", "examinations"
        }:
            unis.add(f"university of {' '.join(tail)}")

    return unis


def _issuer_conflicts(claim_issuer: Any, hit: Dict[str, Any]) -> bool:
    if not claim_issuer:
        return False
    iss = _normalize_ws(str(claim_issuer)).lower()
    if not iss:
        return False

    combined = " ".join(str(hit.get(k) or "") for k in ("text", "circular_no", "file"))
    claim_unis = _extract_named_universities(iss)
    hit_unis = _extract_named_universities(combined)

    if claim_unis:
        if not hit_unis:
            return False
        return claim_unis.isdisjoint(hit_unis)

    if hit_unis and iss in {"vtu", "visvesvaraya technological university"}:
        return "vtu" not in hit_unis
    return iss not in combined.lower()


def _extract_exam_profile(text: Any) -> tuple[set[str], set[str], set[str]]:
    """Extract normalized (semesters, degrees, exam_modes) from an exam phrase or text."""
    raw = str(text or "")
    low = raw.lower()
    sems: set[str] = set()

    if _ALL_SEM_RE.search(raw):
        sems.add("all")

    for match in _SEM_GROUP_BEFORE_RE.finditer(raw):
        group_str = match.group(1)
        for rng in _SEM_RANGE_RE.finditer(group_str):
            s_num = _SEM_TOKEN_MAP.get(rng.group(1).lower())
            e_num = _SEM_TOKEN_MAP.get(rng.group(2).lower())
            if s_num and e_num and int(s_num) <= int(e_num):
                for val in range(int(s_num), int(e_num) + 1):
                    sems.add(str(val))
        for tok in re.findall(_SEM_ORD_PATTERN, group_str, flags=re.IGNORECASE):
            norm = _SEM_TOKEN_MAP.get(tok.lower())
            if norm:
                sems.add(norm)

    for match in _SEM_AFTER_RE.finditer(raw):
        norm = _SEM_TOKEN_MAP.get(match.group(1).lower())
        if norm:
            sems.add(norm)

    degrees: set[str] = set()
    for match in _DEGREE_IN_TEXT_RE.finditer(raw):
        raw_tok = match.group(1).strip()
        if raw_tok == "be":
            # Avoid misclassifying the English verb "be" (e.g. "will be held") as B.E.
            continue
        tok = re.sub(r"[.\s]+", "", raw_tok.lower())
        if tok in {"be", "btech"}:
            degrees.add("ug_eng")
        elif tok in {"bpharm", "bpharma"}:
            degrees.add("bpharm")
        elif tok in {"mpharm", "mpharma"}:
            degrees.add("mpharm")
        else:
            degrees.add(tok)

    modes: set[str] = set()
    for match in _MODE_IN_TEXT_RE.finditer(low):
        tok = re.sub(r"[\s-]+", "", match.group(1).lower())
        if tok in {"revaluation", "challengevaluation"}:
            modes.add("revaluation")
        elif tok in {"supplementary", "backlog", "arrear"}:
            modes.add("supplementary")
        elif tok in {"internal", "cie"}:
            modes.add("internal")
        else:
            modes.add(tok)

    return sems, degrees, modes


def _exams_conflict(claim_exam: Any, hit_text: Any) -> bool:
    if not claim_exam:
        return False
    c_sems, c_degrees, c_modes = _extract_exam_profile(claim_exam)
    h_sems, h_degrees, h_modes = _extract_exam_profile(hit_text)

    if c_sems and h_sems and "all" not in h_sems and "all" not in c_sems and c_sems.isdisjoint(h_sems):
        return True
    if c_degrees and h_degrees and c_degrees.isdisjoint(h_degrees):
        return True
    if c_modes and h_modes and c_modes.isdisjoint(h_modes):
        return True

    c_schemes = set(_SCHEME_YEAR_RE.findall(str(claim_exam)))
    h_schemes = set(_SCHEME_YEAR_RE.findall(str(hit_text or "")))
    if c_schemes and h_schemes and c_schemes.isdisjoint(h_schemes):
        return True

    c_branches = {_normalize_ws(b.lower()) for b in _BRANCH_NAME_RE.findall(str(claim_exam))}
    h_branches = {_normalize_ws(b.lower()) for b in _BRANCH_NAME_RE.findall(str(hit_text or ""))}
    if c_branches and h_branches and c_branches.isdisjoint(h_branches):
        return True

    return False


def _aligned_clauses(claim: Dict[str, Any], hit_text: str) -> List[str]:
    """Return clauses in hit_text that are applicable to the claimed exam (excluding 'other exams')."""
    clauses = _split_clauses(hit_text)
    claim_exam = claim.get("exam")
    if not claim_exam:
        return [c for c in clauses if not _OTHER_EXAMS_CLAUSE_RE.search(c)]

    kept: List[str] = []
    for clause in clauses:
        if _OTHER_EXAMS_CLAUSE_RE.search(clause):
            continue
        if _exams_conflict(claim_exam, clause):
            continue
        kept.append(clause)
    return kept


def _extract_hit_dates(
    hit: Dict[str, Any], claim: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Classify dates inside hit text by event role rather than treating every date as revised."""
    hit_text = str(hit.get("text") or "")
    all_clauses = _split_clauses(hit_text)
    relevant_clauses = _aligned_clauses(claim, hit_text) if claim is not None else all_clauses

    revised: set[str] = set()
    all_revised: set[str] = set()
    original: set[str] = set()
    commencement: set[str] = set()
    deadlines: set[str] = set()
    publication: set[str] = set(_extract_explicit_issue_dates(hit_text))
    all_text_dates: set[str] = set()

    for m in _MESSAGE_DATE_RE.finditer(hit_text):
        iso = _normalize_iso_date(m.group(0))
        if iso is not None:
            all_text_dates.add(iso)

    relevant_set = set(relevant_clauses)
    for clause in all_clauses:
        for m in _OLD_DATE_RE.finditer(clause):
            if (iso := _normalize_iso_date(m.group(1))) is not None:
                original.add(iso)

        for m in _DEADLINE_DATE_RE.finditer(clause):
            if (iso := _normalize_iso_date(m.group(1))) is not None:
                deadlines.add(iso)

        for m in _COMMENCEMENT_DATE_RE.finditer(clause):
            if (iso := _normalize_iso_date(m.group(1))) is not None:
                commencement.add(iso)

        is_deadline_clause = bool(_DEADLINE_CLAUSE_RE.search(clause)) and not bool(
            re.search(r"\b(?:exam(?:ination)?s?)\s+(?:are\s+)?(?:postpon|reschedul|prepon|defer|shift)", clause, re.IGNORECASE)
        )
        is_ambiguous = bool(_AMBIGUOUS_CLAUSE_RE.search(clause)) and not bool(
            _REVISED_EXAM_DATE_RE.search(clause)
        )
        if not is_deadline_clause and not is_ambiguous:
            for m in _REVISED_EXAM_DATE_RE.finditer(clause):
                iso = _normalize_iso_date(m.group(1))
                if iso is None or iso in deadlines:
                    continue
                all_revised.add(iso)
                if clause in relevant_set:
                    revised.add(iso)

    return {
        "revised_exam_dates": revised,
        "all_revised_exam_dates": all_revised,
        "original_exam_dates": original,
        "commencement_dates": commencement,
        "deadline_dates": deadlines,
        "publication_dates": publication,
        "all_text_dates": all_text_dates,
        "metadata_date": _normalize_iso_date(hit.get("date")),
    }


_NON_EXAM_TOPIC_RE = re.compile(
    r"\b(?:holiday|festival|vacation|convocation|tuition\s+fee|hostel\s+fee|scholarship)\b",
    re.IGNORECASE,
)


def _extract_hit_events(text: str) -> set[str]:
    events: set[str] = set()
    for pattern, label in _EVENT_KEYWORDS:
        if label == "cancellation" and _NEGATED_CANCELLATION_RE.search(text) and not re.search(
            r"\b(?:stand|are|is|were|was|remain)\s+cancelled\b", text, re.IGNORECASE
        ):
            continue
        if pattern.search(text):
            events.add(label)
    if _NON_EXAM_TOPIC_RE.search(text):
        events.add("non_exam_topic")
    return events


def _clause_contains_iso(part: str, target_iso: str) -> bool:
    year, month, day = target_iso.split("-")
    day_unpad = str(int(day))
    month_unpad = str(int(month))
    if target_iso in part:
        return True
    if year in part and (
        f"{day}.{month}" in part
        or f"{day}/{month}" in part
        or f"{day}-{month}" in part
        or f"{day_unpad}.{month_unpad}" in part
        or f"{day_unpad}/{month_unpad}" in part
        or f"{day_unpad}-{month_unpad}" in part
    ):
        return True
    for m in _MESSAGE_DATE_RE.finditer(part):
        if _normalize_iso_date(m.group(0)) == target_iso:
            return True
    return False


def _find_best_clause(
    hit_text: Any,
    target_iso: Optional[str] = None,
    *,
    strict_target: bool = False,
    claim_exam: Any = None,
) -> Optional[str]:
    """Find the most relevant clause, avoiding unrelated event fallbacks when target_iso is absent."""
    full_text = str(hit_text).strip() if hit_text is not None else ""
    if not full_text:
        return None
    parts = _split_clauses(full_text)
    if claim_exam:
        aligned_parts = [
            p for p in parts
            if not _OTHER_EXAMS_CLAUSE_RE.search(p) and not _exams_conflict(claim_exam, p)
        ]
    else:
        aligned_parts = parts

    search_pool = aligned_parts or parts
    if target_iso:
        for part in search_pool:
            if _clause_contains_iso(part, target_iso):
                return part
        for part in parts:
            if _clause_contains_iso(part, target_iso):
                return part
        if strict_target:
            return None

    for part in search_pool:
        if (
            any(pat.search(part) for pat, _ in _EVENT_KEYWORDS)
            or (
                _CONTINUATION_CUE_RE.search(part)
                and not _NON_SCHEDULE_UNCHANGED_RE.search(part)
            )
        ):
            return part
    return None if strict_target else full_text


def _find_publication_date_clause(hit_text: Any, pub_iso: str) -> Optional[str]:
    """Return the specific clause containing the printed issue/publication date."""
    for clause in _split_clauses(hit_text):
        if pub_iso in set(_extract_explicit_issue_dates(clause)):
            return clause
    return _find_best_clause(hit_text, pub_iso, strict_target=True)


def _session_conflicts(
    claim_new_date: Optional[str],
    claim_circ: Optional[str],
    hit_dates: Dict[str, Any],
) -> bool:
    """When circular_no is omitted, reject hits whose dates clearly belong to a different session."""
    if claim_circ or not claim_new_date:
        return False
    ref_dates = (
        hit_dates["revised_exam_dates"]
        | hit_dates["original_exam_dates"]
        | hit_dates["commencement_dates"]
        | hit_dates["publication_dates"]
    )
    if hit_dates["metadata_date"]:
        ref_dates = set(ref_dates) | {hit_dates["metadata_date"]}
    if not ref_dates:
        return False

    try:
        claim_dt = datetime.strptime(claim_new_date, "%Y-%m-%d")
    except ValueError:
        return False

    ref_dts = []
    for iso in ref_dates:
        try:
            ref_dts.append(datetime.strptime(iso, "%Y-%m-%d"))
        except ValueError:
            continue
    if not ref_dts:
        return False

    # Same academic session allows normal year-end rollovers (Dec -> Jan),
    # while >180-day gaps indicate a separate earlier/later session.
    return all(abs((claim_dt - dt).days) > 180 and dt.year != claim_dt.year for dt in ref_dts)


def _has_aligned_contradiction_scope(
    claim: Dict[str, Any], hit: Dict[str, Any], hit_dates: Optional[Dict[str, Any]] = None
) -> bool:
    """Check whether claim and hit are tightly aligned enough for a CONTRADICTED verdict."""
    hit_text = str(hit.get("text") or "")
    if _issuer_conflicts(claim.get("issuer"), hit) or _exams_conflict(claim.get("exam"), hit_text):
        return False

    claim_circ = str(claim.get("circular_no") or "").strip() or None
    if _circular_matches(claim_circ, hit):
        return True
    if _circular_conflicts(claim_circ, hit):
        return False
    if claim_circ is not None:
        return False

    # Missing circular_no: require explicit exam match, compatible session, and avoid specialized-stream traps.
    claim_exam = str(claim.get("exam") or "").strip() or None
    if not claim_exam:
        return False

    c_sems, c_degrees, c_modes = _extract_exam_profile(claim_exam)
    h_sems, h_degrees, h_modes = _extract_exam_profile(hit_text)

    if c_sems:
        if not h_sems:
            return False
        if "all" not in h_sems and c_sems.isdisjoint(h_sems):
            return False

    if not c_degrees and (h_degrees & _SPECIALIZED_DEGREES):
        return False
    if not c_modes and (h_modes & _SPECIALIZED_MODES):
        return False

    dates = hit_dates or _extract_hit_dates(hit, claim)
    claim_new_date = _normalize_iso_date(claim.get("new_date"))
    if _session_conflicts(claim_new_date, None, dates):
        return False

    return True


def _is_ambiguous_or_incomplete_hit(aligned_clauses: List[str], hit_dates: Dict[str, Any]) -> bool:
    """Return True when aligned clauses contain pending/hedged terms or unconfirmed approval."""
    if not aligned_clauses:
        return False
    if any(_PENDING_QUALIFICATION_RE.search(c) for c in aligned_clauses):
        return True
    if hit_dates["revised_exam_dates"]:
        return False
    return any(_AMBIGUOUS_CLAUSE_RE.search(c) for c in aligned_clauses)


def _specialized_stream_mismatch(claim_exam: Any, aligned_clauses: List[str]) -> bool:
    """Reject specialized degree/mode hits (e.g. B.Arch, MBA, revaluation) when claim is generic."""
    if not claim_exam or not aligned_clauses:
        return False
    _c_sems, c_degrees, c_modes = _extract_exam_profile(claim_exam)
    if c_degrees and c_modes:
        return False

    evidence_clauses = [
        clause for clause in aligned_clauses
        if any(_extract_exam_profile(clause))
        or _extract_hit_events(clause)
        or _REVISED_EXAM_DATE_RE.search(clause)
    ]
    pool = evidence_clauses or aligned_clauses

    saw_clause_without_spec_degree = False
    saw_clause_without_spec_mode = False
    for clause in pool:
        _h_sems, h_degrees, h_modes = _extract_exam_profile(clause)
        if not (h_degrees & _SPECIALIZED_DEGREES):
            saw_clause_without_spec_degree = True
        if not (h_modes & _SPECIALIZED_MODES):
            saw_clause_without_spec_mode = True

    if not c_degrees and not saw_clause_without_spec_degree:
        return True
    if not c_modes and not saw_clause_without_spec_mode:
        return True
    return False


def _has_internal_conflict(aligned_clauses: List[str], hit_dates: Dict[str, Any]) -> bool:
    """Return True when aligned clauses for the same exam contain conflicting dates or outcomes."""
    if len(hit_dates["revised_exam_dates"]) > 1:
        return True
    firm = [
        c for c in aligned_clauses
        if not (_AMBIGUOUS_CLAUSE_RE.search(c) and not _REVISED_EXAM_DATE_RE.search(c))
        and not _NON_SCHEDULE_UNCHANGED_RE.search(c)
    ]
    if hit_dates["revised_exam_dates"] and any(
        _CONTINUATION_CUE_RE.search(c)
        or _SEMANTIC_CONTRADICTION_CUE_RE.search(c)
        or "cancellation" in _extract_hit_events(c)
        for c in firm
    ):
        return True
    return False


def _hit_contradicts_claim(claim: Dict[str, Any], hit: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return a grounded 'contradicts' payload when explicit aligned hit facts conflict."""
    hit_text = str(hit.get("text") or "")
    if _issuer_conflicts(claim.get("issuer"), hit) or _exams_conflict(claim.get("exam"), hit_text):
        return None

    claim_circ = str(claim.get("circular_no") or "").strip() or None
    if _circular_conflicts(claim_circ, hit):
        return None

    same_circ = _circular_matches(claim_circ, hit)
    if claim_circ and not same_circ:
        return None

    claim_new_date = _normalize_iso_date(claim.get("new_date"))
    claim_notice_date = _normalize_iso_date(claim.get("notice_date"))
    claim_event = str(claim.get("event") or "").strip().lower() or None
    claim_exam = claim.get("exam")

    hit_dates = _extract_hit_dates(hit, claim)
    aligned_clauses = _aligned_clauses(claim, hit_text)
    aligned_text = " ".join(aligned_clauses)

    if not _has_aligned_contradiction_scope(claim, hit, hit_dates):
        return None

    # Ignore clauses that are ambiguous or non-schedule continuation statements ("timings remain unchanged").
    firm_clauses = [
        c for c in aligned_clauses
        if not (_AMBIGUOUS_CLAUSE_RE.search(c) and not _REVISED_EXAM_DATE_RE.search(c))
        and not _NON_SCHEDULE_UNCHANGED_RE.search(c)
    ]
    firm_text = " ".join(firm_clauses)
    firm_events = _extract_hit_events(_strip_benign_qualifications(firm_text))
    hit_revised = hit_dates["revised_exam_dates"]
    hit_old = hit_dates["original_exam_dates"]

    if claim_new_date and claim_event in {"postponement", "reschedule", None}:
        if hit_revised and claim_new_date not in hit_revised:
            target_iso = next(iter(sorted(hit_revised)))
            clause = _find_best_clause(
                aligned_text or hit_text,
                target_iso,
                strict_target=True,
                claim_exam=claim_exam,
            )
            if clause:
                return {
                    "result": "contradicts",
                    "circular_no": hit.get("circular_no"),
                    "file": hit.get("file"),
                    "page": hit.get("page"),
                    "clause": clause,
                }
        if claim_new_date in hit_old and (firm_events & {"postponement", "cancellation", "reschedule"}):
            target_iso = next(iter(sorted(hit_revised))) if hit_revised else claim_new_date
            clause = _find_best_clause(
                aligned_text or hit_text,
                target_iso,
                strict_target=True,
                claim_exam=claim_exam,
            ) or _find_best_clause(aligned_text or hit_text, claim_exam=claim_exam)
            return {
                "result": "contradicts",
                "circular_no": hit.get("circular_no"),
                "file": hit.get("file"),
                "page": hit.get("page"),
                "clause": clause,
            }

    # Only compare publication dates when the hit text itself explicitly verifies a printed issue date,
    # or when a circular-dated claim (without new_date) conflicts with P1's extracted circular date.
    pub_dates = hit_dates["publication_dates"]
    if same_circ and claim_notice_date and pub_dates and claim_notice_date not in pub_dates:
        pub_iso = next(iter(sorted(pub_dates)))
        pub_clause = _find_publication_date_clause(hit_text, pub_iso)
        if pub_clause:
            return {
                "result": "contradicts",
                "circular_no": hit.get("circular_no"),
                "file": hit.get("file"),
                "page": hit.get("page"),
                "clause": pub_clause,
            }
    if (
        same_circ
        and claim_new_date is None
        and claim_notice_date
        and hit_dates["metadata_date"]
        and claim_notice_date != hit_dates["metadata_date"]
    ):
        pub_clause = _find_best_clause(hit_text, claim_exam=claim_exam) or hit_text.strip()
        if pub_clause:
            return {
                "result": "contradicts",
                "circular_no": hit.get("circular_no"),
                "file": hit.get("file"),
                "page": hit.get("page"),
                "clause": pub_clause,
            }

    has_firm_continuation = any(_CONTINUATION_CUE_RE.search(c) for c in firm_clauses)

    if claim_event == "cancellation" and (
        ("postponement" in firm_events and "cancellation" not in firm_events)
        or has_firm_continuation
    ):
        return {
            "result": "contradicts",
            "circular_no": hit.get("circular_no"),
            "file": hit.get("file"),
            "page": hit.get("page"),
            "clause": _find_best_clause(firm_text or hit_text, claim_exam=claim_exam),
        }

    if claim_event in {"postponement", "reschedule"}:
        if "cancellation" in firm_events:
            canc_clause = next(
                (c for c in firm_clauses if "cancellation" in _extract_hit_events(c)),
                None,
            )
            return {
                "result": "contradicts",
                "circular_no": hit.get("circular_no"),
                "file": hit.get("file"),
                "page": hit.get("page"),
                "clause": canc_clause or _find_best_clause(firm_text or hit_text, claim_exam=claim_exam),
            }
        # Firm aligned continuation/retention/withdrawal overrides prior postponement wording.
        if has_firm_continuation:
            cont_clause = next(
                (c for c in firm_clauses if _CONTINUATION_CUE_RE.search(c)),
                None,
            )
            return {
                "result": "contradicts",
                "circular_no": hit.get("circular_no"),
                "file": hit.get("file"),
                "page": hit.get("page"),
                "clause": cont_clause or _find_best_clause(firm_text or hit_text, claim_exam=claim_exam),
            }

    return None


def _has_sufficient_aligned_claim(claim: Dict[str, Any], hits: List[Dict[str, Any]]) -> bool:
    """Reject claims with conflicting issuer/exam or missing core verification fields."""
    has_actionable = any(
        claim.get(k) is not None and str(claim.get(k)).strip() != ""
        for k in ("event", "new_date", "notice_date")
    )
    if not has_actionable:
        return False

    claim_issuer = claim.get("issuer")
    claim_exam = claim.get("exam")
    claim_circ = str(claim.get("circular_no") or "").strip() or None
    claim_new_date = _normalize_iso_date(claim.get("new_date"))
    claim_event = str(claim.get("event") or "").strip().lower() or None

    any_compatible = False
    for hit in hits:
        hit_text = str(hit.get("text") or "")
        if _issuer_conflicts(claim_issuer, hit):
            continue
        if _exams_conflict(claim_exam, hit_text):
            continue

        hit_dates = _extract_hit_dates(hit, claim)
        if _session_conflicts(claim_new_date, claim_circ, hit_dates):
            continue

        if (
            claim_event in {"postponement", "reschedule"}
            and claim_new_date is None
            and not claim_circ
            and hit_dates["revised_exam_dates"]
        ):
            continue
        any_compatible = True
        break
    return any_compatible


def _strip_benign_qualifications(text: str) -> str:
    """Remove cancellation denials and superseded-prior-schedule phrases before conflict checks."""
    cleaned = _CANCELLATION_DENIED_PHRASE_RE.sub(" ", text)
    return _HISTORICAL_SUPERSEDED_RE.sub(" ", cleaned)


def _is_support_grounded(
    claim: Dict[str, Any], matched_hit: Dict[str, Any], clause_str: Optional[str] = None
) -> bool:
    """Ensure LLM 'supports' is never accepted when evidence is unrelated, ambiguous, or missing dates."""
    hit_text = str(matched_hit.get("text") or "")
    if _issuer_conflicts(claim.get("issuer"), matched_hit):
        return False
    if _exams_conflict(claim.get("exam"), hit_text):
        return False

    claim_circ = str(claim.get("circular_no") or "").strip() or None
    if _circular_conflicts(claim_circ, matched_hit):
        return False

    hit_dates = _extract_hit_dates(matched_hit, claim)
    claim_new_date = _normalize_iso_date(claim.get("new_date"))
    if _session_conflicts(claim_new_date, claim_circ, hit_dates):
        return False

    aligned_clauses = _aligned_clauses(claim, hit_text)
    if not aligned_clauses:
        return False
    if _specialized_stream_mismatch(claim.get("exam"), aligned_clauses):
        return False
    if _has_internal_conflict(aligned_clauses, hit_dates):
        return False

    # Validate the LLM-selected verbatim clause itself against claim programme/exam/date rules.
    if clause_str and _normalize_ws(clause_str) in _normalize_ws(hit_text):
        for sub_clause in _split_clauses(clause_str):
            if _OTHER_EXAMS_CLAUSE_RE.search(sub_clause) or _exams_conflict(claim.get("exam"), sub_clause):
                return False
            if claim.get("exam") and _specialized_stream_mismatch(claim.get("exam"), [sub_clause]):
                return False

    _compacted, omitted_important = _compact_hit_text_with_meta(hit_text, claim)
    if omitted_important:
        return False
    aligned_text = " ".join(aligned_clauses)

    claim_notice_date = _normalize_iso_date(claim.get("notice_date"))
    if claim_notice_date and (
        (hit_dates["publication_dates"] and claim_notice_date not in hit_dates["publication_dates"])
        or (
            claim_new_date is None
            and hit_dates["metadata_date"]
            and claim_notice_date != hit_dates["metadata_date"]
        )
    ):
        return False

    claim_event = str(claim.get("event") or "").strip().lower() or None
    if _is_ambiguous_or_incomplete_hit(aligned_clauses, hit_dates):
        return False

    claim_events = _extract_hit_events(claim_event) if claim_event else set()
    if not claim_events and claim_event:
        claim_events = {claim_event}
    hit_events = _extract_hit_events(aligned_text) or _extract_hit_events(hit_text)

    if claim_events and hit_events:
        compatible = set(claim_events)
        if claim_events & {"postponement", "reschedule"}:
            compatible |= {"postponement", "reschedule"}
            if _REVISED_TIMETABLE_CUE_RE.search(aligned_text) or hit_dates["revised_exam_dates"]:
                compatible.add("timetable")
        elif "timetable" in claim_events:
            compatible |= {"timetable", "postponement", "reschedule"}
        if compatible.isdisjoint(hit_events):
            return False

    if claim_event in {"postponement", "reschedule"}:
        if claim_new_date is not None:
            if claim_new_date not in hit_dates["revised_exam_dates"]:
                return False
        elif not claim_circ and hit_dates["revised_exam_dates"]:
            return False
    elif claim_new_date is not None:
        non_pub_dates = (
            hit_dates["revised_exam_dates"]
            | hit_dates["commencement_dates"]
            | hit_dates["deadline_dates"]
            | hit_dates["original_exam_dates"]
            | (hit_dates["all_text_dates"] - hit_dates["publication_dates"])
        )
        if claim_new_date not in non_pub_dates:
            return False

    return True


_SEMANTIC_CONTRADICTION_CUE_RE = re.compile(
    r"\b(?:reject\w*|declin\w*|refus\w*|deni\w*|deny|disapprov\w*|dismiss\w*|"
    r"turned\s+down|overrul\w*|disallow\w*|called\s+off|"
    r"not\s+(?:approv\w*|accept\w*|granted|permitted|entertained|accorded)|"
    r"approval\s+(?:was\s+)?(?:withheld|denied|refused)|"
    r"withdrawn|revok\w*|supersed\w*|cancell?\w*|"
    r"retained|unaltered|unmodified|intact|continue\s+to\s+apply|"
    r"no\s+(?:such|postponement|cancellation|rescheduling|change)|false|fake|hoax|"
    r"untrue|incorrect|invalid|shall\s+proceed|held\s+as\s+scheduled|"
    r"remain(?:s)?\s+(?:unchanged|unaltered))\b",
    re.IGNORECASE,
)


def _is_contradiction_grounded(
    claim: Dict[str, Any], matched_hit: Dict[str, Any], clause_str: Optional[str]
) -> bool:
    """Validate LLM 'contradicts' verdicts using the same exam/issuer/session rules."""
    hit_text = str(matched_hit.get("text") or "")
    if _issuer_conflicts(claim.get("issuer"), matched_hit):
        return False
    if _exams_conflict(claim.get("exam"), hit_text):
        return False

    claim_circ = str(claim.get("circular_no") or "").strip() or None
    hit_dates = _extract_hit_dates(matched_hit, claim)
    claim_event = str(claim.get("event") or "").strip().lower() or None
    claim_events = _extract_hit_events(claim_event) if claim_event else set()
    aligned_clauses = _aligned_clauses(claim, hit_text)
    if not aligned_clauses:
        return False
    aligned_text = " ".join(aligned_clauses)

    # Altered circular number on an otherwise matching notice:
    if _circular_conflicts(claim_circ, matched_hit):
        hit_events = _extract_hit_events(aligned_text)
        if claim_events and hit_events and claim_events.isdisjoint(hit_events):
            return False
        return not _is_ambiguous_or_incomplete_hit(aligned_clauses, hit_dates)

    if not _has_aligned_contradiction_scope(claim, matched_hit, hit_dates):
        return False

    if _is_ambiguous_or_incomplete_hit(aligned_clauses, hit_dates):
        return False

    if _hit_contradicts_claim(claim, matched_hit) is not None:
        return True

    # Require explicit verbatim clause grounding and actual conflicting cues/dates.
    if not clause_str or _normalize_ws(clause_str) not in _normalize_ws(hit_text):
        return False
    if _OTHER_EXAMS_CLAUSE_RE.search(clause_str) or _exams_conflict(claim.get("exam"), clause_str):
        return False

    claim_new_date = _normalize_iso_date(claim.get("new_date"))
    if claim_event in {"postponement", "reschedule"}:
        # Reject contradiction when hit confirms the claimed revised date without opposing cues.
        has_semantic_conflict = bool(
            _SEMANTIC_CONTRADICTION_CUE_RE.search(clause_str)
            or any(_CONTINUATION_CUE_RE.search(c) for c in aligned_clauses)
            or "cancellation" in _extract_hit_events(aligned_text)
        )
        if claim_new_date and claim_new_date in hit_dates["revised_exam_dates"] and not has_semantic_conflict:
            return False
        if not hit_dates["revised_exam_dates"] and not has_semantic_conflict:
            return False
        return bool(hit_dates["revised_exam_dates"] or has_semantic_conflict)

    return True


def _resolve_hit(
    hits: List[Dict[str, Any]], hit_index: Any, clause: Optional[str]
) -> Optional[Dict[str, Any]]:
    """Resolve the matching hit strictly from the retrieved hits list."""
    idx: Optional[int] = None
    if isinstance(hit_index, int) and not isinstance(hit_index, bool):
        idx = hit_index
    elif isinstance(hit_index, str) and hit_index.strip().isdigit():
        idx = int(hit_index.strip())

    if idx is not None and 0 <= idx < len(hits):
        return hits[idx]

    if clause:
        norm_clause = _normalize_ws(clause)
        if norm_clause:
            for hit in hits:
                hit_text = _normalize_ws(str(hit.get("text") or ""))
                if norm_clause in hit_text:
                    return hit
    return None


def _ground_clause(candidate: Any, hit_text: Any) -> Optional[str]:
    """Return candidate if grounded in hit_text, otherwise fall back to hit_text."""
    full_text = str(hit_text).strip() if hit_text is not None else ""
    if not full_text:
        return None

    if isinstance(candidate, str) and candidate.strip():
        cand = candidate.strip()
        if _normalize_ws(cand) in _normalize_ws(full_text):
            return cand

    return full_text


_CORRIGENDUM_OR_CONFLICT_BOOST_RE = re.compile(
    r"\b(?:corrigendum|addendum|erratum|withdrawn|revok\w*|supersed\w*|"
    r"cancell?\w*|turned\s+down|rejected|not\s+approv\w*|"
    r"remain(?:s)?\s+unchanged|retained)\b",
    re.IGNORECASE,
)

_CORRIGENDUM_HEADER_RE = re.compile(r"\b(?:corrigendum|addendum|erratum)\b", re.IGNORECASE)


def _select_verify_hits(
    claim: Dict[str, Any], all_hits: List[Dict[str, Any]], max_hits: int = MAX_VERIFY_HITS
) -> List[Dict[str, Any]]:
    """Select up to max_hits aligned hits, promoting rank>=3 corrigenda/exact matches."""
    if len(all_hits) <= max_hits:
        return list(all_hits)

    claim_issuer = claim.get("issuer")
    claim_exam = claim.get("exam")
    claim_circ = str(claim.get("circular_no") or "").strip() or None
    claim_new_date = _normalize_iso_date(claim.get("new_date"))
    c_sems, _c_deg, _c_mode = _extract_exam_profile(claim_exam) if claim_exam else (set(), set(), set())

    scored: List[Tuple[int, int, Dict[str, Any]]] = []
    for idx, hit in enumerate(all_hits):
        hit_text = str(hit.get("text") or "")
        if _issuer_conflicts(claim_issuer, hit) or _exams_conflict(claim_exam, hit_text):
            scored.append((-100, idx, hit))
            continue

        hit_dates = _extract_hit_dates(hit, claim)
        if _session_conflicts(claim_new_date, claim_circ, hit_dates):
            scored.append((-100, idx, hit))
            continue

        if _circular_conflicts(claim_circ, hit):
            scored.append((-10, idx, hit))
            continue

        aligned_clauses = _aligned_clauses(claim, hit_text)
        if claim_exam and _specialized_stream_mismatch(claim_exam, aligned_clauses):
            scored.append((-50, idx, hit))
            continue

        priority = 0
        if _circular_matches(claim_circ, hit):
            priority += 20
        elif claim_circ and not hit.get("circular_no") and any(
            _CORRIGENDUM_HEADER_RE.search(c) for c in aligned_clauses
        ):
            # Promote aligned un-numbered corrigenda so omitted metadata does not hide reversals.
            priority += 20
        if any(_CORRIGENDUM_OR_CONFLICT_BOOST_RE.search(_strip_benign_qualifications(c)) for c in aligned_clauses):
            priority += 15
        if hit_dates["revised_exam_dates"] or hit_dates["original_exam_dates"]:
            priority += 4
        if c_sems:
            h_sems, _h_deg, _h_mode = _extract_exam_profile(hit_text)
            if h_sems and ("all" in h_sems or not c_sems.isdisjoint(h_sems)):
                priority += 4
        scored.append((priority, idx, hit))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [hit for _prio, _idx, hit in scored[:max_hits]]


def _sibling_blocks_support(
    claim: Dict[str, Any], matched_hit: Dict[str, Any], all_hits: List[Dict[str, Any]]
) -> bool:
    """Return True if any aligned sibling hit opposes or undermines the supporting hit."""
    claim_issuer = claim.get("issuer")
    claim_exam = claim.get("exam")
    claim_circ = str(claim.get("circular_no") or "").strip() or None
    claim_new_date = _normalize_iso_date(claim.get("new_date"))
    claim_event = str(claim.get("event") or "").strip().lower() or None

    for other_hit in all_hits:
        if other_hit is matched_hit:
            continue
        other_text = str(other_hit.get("text") or "")
        if _issuer_conflicts(claim_issuer, other_hit) or _exams_conflict(claim_exam, other_text):
            continue
        if _circular_conflicts(claim_circ, other_hit):
            continue

        other_dates = _extract_hit_dates(other_hit, claim)
        if _session_conflicts(claim_new_date, claim_circ, other_dates):
            continue

        aligned_clauses = _aligned_clauses(claim, other_text)
        if not aligned_clauses:
            continue
        if claim_exam and _specialized_stream_mismatch(claim_exam, aligned_clauses):
            continue

        # Ignore un-numbered siblings unless they explicitly act as corrigenda/reversals.
        same_circ = _circular_matches(claim_circ, other_hit)
        is_unnumbered_corrigendum = bool(
            claim_circ and not other_hit.get("circular_no") and any(
                _CORRIGENDUM_HEADER_RE.search(c) for c in aligned_clauses
            )
        )
        if claim_circ and not same_circ and not is_unnumbered_corrigendum:
            continue

        if _is_ambiguous_or_incomplete_hit(aligned_clauses, other_dates):
            return True

        cleaned_clauses = [_strip_benign_qualifications(c) for c in aligned_clauses]
        if claim_event in {"postponement", "reschedule"}:
            if claim_new_date and other_dates["revised_exam_dates"] and (
                claim_new_date not in other_dates["revised_exam_dates"]
            ):
                return True
            if any(
                _SEMANTIC_CONTRADICTION_CUE_RE.search(c)
                or _CONTINUATION_CUE_RE.search(c)
                or "cancellation" in _extract_hit_events(c)
                for c in cleaned_clauses
            ):
                return True

    return False


def _validate_llm_verdict(
    verdict: str,
    claim: Dict[str, Any],
    matched_hit: Dict[str, Any],
    clause_str: Optional[str],
    all_hits: Optional[List[Dict[str, Any]]] = None,
) -> Optional[Dict[str, Any]]:
    """Shared validation gate for both LLM 'supports' and 'contradicts' outputs."""
    if verdict == "supports":
        det_contradiction = _hit_contradicts_claim(claim, matched_hit)
        if det_contradiction is not None:
            return det_contradiction
        if not _is_support_grounded(claim, matched_hit, clause_str):
            return _not_found_result()
        if all_hits and _sibling_blocks_support(claim, matched_hit, all_hits):
            return _not_found_result()
        return None

    if verdict == "contradicts":
        if not _is_contradiction_grounded(claim, matched_hit, clause_str):
            return _not_found_result()
        return None

    return _not_found_result()


def verify(claim: Dict[str, Any], hits: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Verify an extracted claim against retrieved circular hits.

    Args:
        claim: Dict containing extracted claims.
        hits: List of retrieved search hit dictionaries.

    Returns:
        dict: {
            "result": "supports" | "contradicts" | "not_found",
            "circular_no": str or None,
            "file": str or None,
            "page": int or None,
            "clause": str or None
        }
    """
    start = time.perf_counter()
    all_hits = list(hits) if hits else []
    selected_hits: List[Dict[str, Any]] = []
    try:
        if not all_hits or not _has_claim_content(claim):
            return _not_found_result()

        # Negated/denial claims must never produce "supports" / false VERIFIED.
        if isinstance(claim, dict) and bool(claim.get("is_negated")):
            return _not_found_result()

        # Inspect all P2-returned hits deterministically so rank>=3 corrigenda are not missed.
        if not _has_sufficient_aligned_claim(claim, all_hits):
            return _not_found_result()

        for hit in all_hits:
            det_contradiction = _hit_contradicts_claim(claim, hit)
            if det_contradiction is not None:
                return det_contradiction

        selected_hits = _select_verify_hits(claim, all_hits, MAX_VERIFY_HITS)
        if not selected_hits or not _has_sufficient_aligned_claim(claim, selected_hits):
            return _not_found_result()

        compact_claim = {
            k: v
            for k, v in claim.items()
            if k != "is_negated" and v is not None and str(v).strip() != ""
        }
        formatted_hits = []
        for idx, hit in enumerate(selected_hits):
            entry: Dict[str, Any] = {
                "index": idx,
                "text": _compact_hit_text(hit.get("text"), compact_claim),
            }
            for meta_key in ("circular_no", "date", "file", "page"):
                if hit.get(meta_key) is not None:
                    entry[meta_key] = hit.get(meta_key)
            formatted_hits.append(entry)

        prompt = json.dumps(
            {"claim": compact_claim, "hits": formatted_hits},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        raw_result = chat_json(prompt=prompt, system_prompt=_SYSTEM_PROMPT)

        verdict_raw = raw_result.get("result")
        verdict = (
            str(verdict_raw).strip().lower() if isinstance(verdict_raw, str) else "not_found"
        )
        if verdict not in VALID_RESULTS or verdict == "not_found":
            return _not_found_result()

        raw_clause = raw_result.get("clause")
        clause_str = raw_clause.strip() if isinstance(raw_clause, str) and raw_clause.strip() else None
        matched_hit = _resolve_hit(selected_hits, raw_result.get("hit_index"), clause_str)
        if matched_hit is None:
            return _not_found_result()
        if clause_str is None:
            clause_str = _find_best_clause(
                matched_hit.get("text"),
                _normalize_iso_date(claim.get("new_date")),
                claim_exam=claim.get("exam"),
            )

        gated = _validate_llm_verdict(verdict, claim, matched_hit, clause_str, all_hits=all_hits)
        if gated is not None:
            return gated

        grounded_clause = _ground_clause(clause_str, matched_hit.get("text"))
        return {
            "result": verdict,
            "circular_no": matched_hit.get("circular_no"),
            "file": matched_hit.get("file"),
            "page": matched_hit.get("page"),
            "clause": grounded_clause,
        }
    finally:
        elapsed = time.perf_counter() - start
        logger.info("[P3 PERFORMANCE] verify: %.2f seconds (hits=%d)", elapsed, len(selected_hits))
