"""
Module: core/retriever.py
Owner: P2 (index/search/evaluation)

Purpose:
Retrieve relevant circular clauses. Keyword (BM25) and meaning (embedding)
rankings are merged with Reciprocal Rank Fusion.
"""
import re
from typing import List, Dict, Any

from core.index import get_index, get_embeddings, tokenize

RRF_K = 60
POOL = 200  # how far down each list we look
_CIRC_IN_QUERY_RE = re.compile(
    r"\b([A-Z]{2,}(?:/[A-Za-z0-9().,-]+){2,}|\d{3,4}/\d{4})\b"
)
_SHORT_CIRC_IN_QUERY_RE = re.compile(
    r"\b(?:circular|ref\.?|no\.?)\s*(?:no\.?\s*[:\-]?\s*)?(\d{2,5})\b",
    re.IGNORECASE,
)
_DATE_IN_QUERY_RE = re.compile(
    r"\b(?:(20\d{2})-(\d{2})-(\d{2})|(\d{1,2})[./-](\d{1,2})[./-](20\d{2}))\b"
)
_SEM_ORD = r"(?:VIII|VII|VI|IV|V|III|II|I|[1-8](?:st|nd|rd|th))"
_SEM_GROUP = rf"(?:{_SEM_ORD})(?:\s*(?:/|&|,|\band\b|-)\s*(?:{_SEM_ORD}))*"
_SEM_IN_QUERY_RE = re.compile(
    rf"\b(?:({_SEM_GROUP})[\s/-]*sem(?:ester)?s?|sem(?:ester)?s?[\s:\-]*({_SEM_GROUP}))\b",
    re.IGNORECASE,
)


def _norm_circ(val: Any) -> str:
    return re.sub(r"\s+", "", str(val or "")).lower().rstrip(".,;:")


def _circ_tail(norm_circ: str) -> str:
    if "/" not in norm_circ:
        return ""
    tail = norm_circ.rsplit("/", 1)[-1]
    return tail if len(tail) >= 2 and any(ch.isdigit() for ch in tail) else ""


def _circ_matches_boundary(qc: str, c_circ: str, c_text_norm: str) -> bool:
    if qc == c_circ:
        return True
    return bool(re.search(rf"(?:^|[^a-z0-9/]){re.escape(qc)}(?:$|[^a-z0-9])", c_text_norm))


def _query_date_variants(text: str) -> set[str]:
    variants: set[str] = set()
    for y1, m1, d1, d2, m2, y2 in _DATE_IN_QUERY_RE.findall(text or ""):
        if y1:
            y, m, d = int(y1), int(m1), int(d1)
        else:
            y, m, d = int(y2), int(m2), int(d2)
        if 1 <= m <= 12 and 1 <= d <= 31:
            variants.update({
                f"{y:04d}-{m:02d}-{d:02d}",
                f"{d:02d}/{m:02d}/{y:04d}",
                f"{d:02d}.{m:02d}.{y:04d}",
                f"{d:02d}-{m:02d}-{y:04d}",
                f"{d}/{m}/{y:04d}",
                f"{d}.{m}.{y:04d}",
                f"{d}-{m}-{y:04d}",
            })
    return variants


def search(text: str, k: int = 5) -> List[Dict[str, Any]]:
    """
    Search for matching circular chunks given query text.

    Returns:
        List of dicts: {"text", "circular_no", "date", "file", "page", "score"}
    """
    bm25, clauses = get_index()
    emb, model = get_embeddings()
    n = len(clauses)

    bm_scores = bm25.get_scores(tokenize(text))
    qv = model.encode(text, normalize_embeddings=True)
    dense = emb @ qv

    bm_rank = sorted(range(n), key=lambda i: bm_scores[i], reverse=True)
    de_rank = sorted(range(n), key=lambda i: dense[i], reverse=True)

    fused = {}
    for r, i in enumerate(bm_rank[:POOL]):
        if bm_scores[i] > 0:  # only words that actually matched
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r + 1)
    for r, i in enumerate(de_rank[:POOL]):
        fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r + 1)

    query_circs = {_norm_circ(m) for m in _CIRC_IN_QUERY_RE.findall(text or "") if _norm_circ(m)}
    query_tails = {_circ_tail(qc) for qc in query_circs if _circ_tail(qc)}
    query_tails.update(t.lower() for t in _SHORT_CIRC_IN_QUERY_RE.findall(text or ""))
    date_vars = _query_date_variants(text)
    sem_tokens = {
        tok.lower()
        for a, b in _SEM_IN_QUERY_RE.findall(text or "")
        for tok in re.findall(_SEM_ORD, a or b, re.IGNORECASE)
    }
    if query_circs or query_tails or date_vars or sem_tokens:
        for i, c in enumerate(clauses):
            c_circ = _norm_circ(c.get("circular_no"))
            c_text = c.get("text") or ""
            c_text_norm = _norm_circ(c_text)
            if query_circs and any(_circ_matches_boundary(qc, c_circ, c_text_norm) for qc in query_circs):
                fused[i] = fused.get(i, 0.0) + 1.0
            elif query_tails and (
                (c_circ and any(c_circ.endswith("/" + t) for t in query_tails))
                or any(re.search(rf"/{re.escape(t)}(?:$|[^a-z0-9])", c_text_norm) for t in query_tails)
            ):
                fused[i] = fused.get(i, 0.0) + 0.4
            if i in fused:
                if date_vars and any(dv in c_text for dv in date_vars):
                    fused[i] += 0.25
                if sem_tokens and any(
                    re.search(rf"\b{re.escape(st)}\b", c_text, re.IGNORECASE) for st in sem_tokens
                ):
                    fused[i] += 0.05

    top = sorted(fused, key=lambda i: fused[i], reverse=True)[:k]
    hits = []
    for i in top:
        c = clauses[i]
        hits.append({
            "text": c["text"],
            "circular_no": c["circular_no"],
            "date": c["date"],
            "file": c["file"],
            "page": c["page"],
            "score": float(fused[i]),
        })
    return hits