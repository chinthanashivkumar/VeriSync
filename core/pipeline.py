"""
Module: core/pipeline.py
Owner: P4 (forgery/verdict/app/repo)

Purpose:
End-to-end verification pipeline coordinating claim extraction, retrieval,
evidence verification, forgery checks, and final verdict determination.
"""
from typing import Any, Dict, List, Optional, Set

from core.claim_extractor import extract_claim
from core.forgery_rules import check_forgery
from core.retriever import search
from core.verdict import decide
from core.verifier import verify


def known_numbers() -> Optional[Set[str]]:
    """
    Return set of known circular numbers indexed in the system.
    Returns None if known circular repository is not yet available.
    """
    # TODO [P1/P2]: Return all indexed circular numbers from database / index metadata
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

    # Stage 3: Verify claim against evidence
    try:
        evidence = verify(claim, hits)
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
        "flags": flags,
        "hits": hits,
    }
