"""
Module: core/verifier.py
Owner: P3 (LLM/claims/verifier)

Purpose:
Compare extracted claims against retrieved circular evidence clauses to verify consistency.
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Dict, List, Optional

from core.llm import chat_json

logger = logging.getLogger(__name__)

VALID_RESULTS = {"supports", "contradicts", "not_found"}

_SYSTEM_PROMPT = """Verify a forwarded VTU claim using ONLY the provided retrieved "hits".
Return one JSON object: {"result":"supports"|"contradicts"|"not_found","hit_index":int|null,"clause":str|null}
Rules:
- Never use outside knowledge or invent evidence.
- "supports": a hit directly confirms the claim's key facts (event, exam, dates, circular_no if claimed).
- "contradicts": a hit conflicts with the claim (different date, opposite status, or conflicting circular details).
- "not_found": hits are unrelated or lack sufficient evidence.
- When supports/contradicts, set "hit_index" and set "clause" to one concise verbatim sentence or phrase (under 30 words) copied from that hit's "text"; otherwise null."""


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
    try:
        if not hits or not _has_claim_content(claim):
            return _not_found_result()

        # Negated/denial claims must never produce "supports" / false VERIFIED.
        if isinstance(claim, dict) and bool(claim.get("is_negated")):
            return _not_found_result()

        compact_claim = {
            k: v
            for k, v in claim.items()
            if k != "is_negated" and v is not None and str(v).strip() != ""
        }
        formatted_hits = [
            {
                "index": idx,
                "circular_no": hit.get("circular_no"),
                "date": hit.get("date"),
                "file": hit.get("file"),
                "page": hit.get("page"),
                "text": hit.get("text"),
            }
            for idx, hit in enumerate(hits)
        ]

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
        clause_str = raw_clause.strip() if isinstance(raw_clause, str) else None
        matched_hit = _resolve_hit(hits, raw_result.get("hit_index"), clause_str)
        if matched_hit is None:
            return _not_found_result()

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
        logger.info("[P3 PERFORMANCE] verify: %.2f seconds", elapsed)
