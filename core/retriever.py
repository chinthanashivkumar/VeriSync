"""
Module: core/retriever.py
Owner: P2 (index/search/evaluation)

Purpose:
Retrieve relevant circular clauses. Keyword (BM25) and meaning (embedding)
rankings are merged with Reciprocal Rank Fusion.
"""
from typing import List, Dict, Any

from core.index import get_index, get_embeddings, tokenize

RRF_K = 60
POOL = 200  # how far down each list we look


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