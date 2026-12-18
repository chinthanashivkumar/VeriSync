"""
Module: core/pipeline.py
Owner: P4 (forgery/verdict/app/repo)

Purpose:
End-to-end verification pipeline coordinating claim extraction, retrieval,
evidence verification, forgery checks, and final verdict determination.
"""
import csv
import functools
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from core.claim_extractor import extract_claim
from core.forgery_rules import check_forgery, normalize_number
from core.retriever import search
from core.verdict import decide
from core.official_verification import verify_with_official_fallback
from core.verifier import verify

_TRACKING_SHEET_PATH = Path(__file__).resolve().parent.parent / "store" / "tracking_sheet.csv"


@functools.lru_cache(maxsize=1)
def known_numbers() -> Optional[Set[str]]:
    """
    Return set of normalized known circular numbers read from store/tracking_sheet.csv.
    Returns None if the tracking sheet is missing or unreadable.
    """
    # TODO [P1/P2]: Return all indexed circular numbers from database / index metadata
    try:
        with open(_TRACKING_SHEET_PATH, mode="r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "circular number" not in reader.fieldnames:
                return None
            numbers: Set[str] = set()
            for row in reader:
                if (row.get("source") or "").strip() != "hand_verified":
                    continue
                norm = normalize_number(row.get("circular number"))
                if norm:
                    numbers.add(norm)
            return numbers
    except Exception:
        return None


def build_query(claim: Optional[Dict[str, Any]], message: str) -> str:
    """Build retrieval query from extracted claim fields or fall back to raw message."""
    if not claim or not isinstance(claim, dict):
        return (message or "").strip()

    query_parts: List[str] = []
    for k in ("event", "exam", "circular_no", "new_date"):
        val = claim.get(k)
        if val is not None:
            s_val = str(val).strip()
            if s_val:
                query_parts.append(s_val)

    if query_parts:
        return " ".join(query_parts).strip()
    return (message or "").strip()


def verify_notice(message: str) -> Dict[str, Any]:
    """
    Run end-to-end verification on a forwarded notice.

    Args:
        message: Raw text of forwarded circular or notice.

    Returns:
        dict: {
            "verdict": "Verified" | "Contradicted" | "Unverified",
            "claim": dict,
            "evidence": dict,
            "flags": list,
            "hits": list,
            "error"?: str (optional explanation if a stage failed)
        }
    """
    # Stage 1: Extract claim
    try:
        claim = extract_claim(message)
        if isinstance(claim, dict) and not claim.get("raw_text"):
            claim["raw_text"] = message
        if not isinstance(claim, dict):
            return {
                "verdict": "Unverified",
                "claim": {},
                "evidence": {},
                "flags": [],
                "hits": [],
                "error": "Stage 'extract_claim' returned invalid shape (expected dict).",
            }
    except Exception as exc:
        return {
            "verdict": "Unverified",
            "claim": {},
            "evidence": {},
            "flags": [],
            "hits": [],
            "error": f"Stage 'extract_claim' failed: {exc}",
        }

    has_claim = any(claim.get(k) for k in ("event", "circular_no", "new_date"))
    if not has_claim:
        return {
            "verdict": "Unverified",
            "claim": claim,
            "evidence": {
                "result": "not_found",
                "circular_no": None,
                "file": None,
                "page": None,
                "clause": None,
            },
            "flags": [],
            "hits": [],
            "reason": "no_claim_fields",
        }

    has_fact = bool(claim.get("circular_no") or claim.get("new_date"))
    if not has_fact:
        return {
            "verdict": "Unverified",
            "claim": claim,
            "evidence": {
                "result": "not_found",
                "circular_no": None,
                "file": None,
                "page": None,
                "clause": None,
            },
            "flags": [],
            "hits": [],
            "reason": "insufficient_claim",
        }

    # Stage 2: Search evidence
    try:
        query = build_query(claim, message)
        hits = search(query)
        if not isinstance(hits, list):
            return {
                "verdict": "Unverified",
                "claim": claim,
                "evidence": {},
                "flags": [],
                "hits": [],
                "error": "Stage 'search' returned invalid shape (expected list).",
            }
    except Exception as exc:
        return {
            "verdict": "Unverified",
            "claim": claim,
            "evidence": {},
            "flags": [],
            "hits": [],
            "error": f"Stage 'search' failed: {exc}",
        }

    # Stage 3: Verify claim against evidence (with official VTU fallback on not_found)
    official_provenance: Dict[str, Any] = {
        "used_official_fallback": False,
        "official_source_url": None,
        "official_pdf_url": None,
        "official_page": None,
    }
    try:
        evidence, official_provenance = verify_with_official_fallback(claim, hits, verify_fn=verify)
        if not isinstance(evidence, dict) or "result" not in evidence:
            return {
                "verdict": "Unverified",
                "claim": claim,
                "evidence": evidence if isinstance(evidence, dict) else {},
                "flags": [],
                "hits": hits,
                "error": "Stage 'verify' returned invalid shape (expected dict with 'result').",
            }
    except Exception as exc:
        return {
            "verdict": "Unverified",
            "claim": claim,
            "evidence": {},
            "flags": [],
            "hits": hits,
            "error": f"Stage 'verify' failed: {exc}",
        }

    # Stage 4: Check forgery rules
    try:
        flags = check_forgery(claim, known_numbers=known_numbers())
        if not isinstance(flags, list):
            return {
                "verdict": "Unverified",
                "claim": claim,
                "evidence": evidence,
                "flags": [],
                "hits": hits,
                "error": "Stage 'check_forgery' returned invalid shape (expected list).",
            }
    except Exception as exc:
        return {
            "verdict": "Unverified",
            "claim": claim,
            "evidence": evidence,
            "flags": [],
            "hits": hits,
            "error": f"Stage 'check_forgery' failed: {exc}",
        }

    # Stage 5: Decide final verdict
    try:
        verdict = decide(evidence.get("result", "not_found"), flags)
    except Exception as exc:
        return {
            "verdict": "Unverified",
            "claim": claim,
            "evidence": evidence,
            "flags": flags,
            "hits": hits,
            "error": f"Stage 'decide' failed: {exc}",
        }

    return {
        "verdict": verdict,
        "claim": claim,
        "evidence": evidence,
        "official_provenance": official_provenance,
        "flags": flags,
        "hits": hits,
    }
