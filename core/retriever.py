"""
Module: core/retriever.py
Owner: P2 (index/search/evaluation)

Purpose:
Retrieve relevant circular clauses given a query string.
"""
from typing import List, Dict, Any

from core.index import get_index, tokenize


def search(text: str, k: int = 5) -> List[Dict[str, Any]]:
    """
    Search for matching circular chunks given query text.

    Args:
        text: Query string.
        k: Number of hits to return.

    Returns:
        List of dicts: {"text", "circular_no", "date", "file", "page", "score"}
    """
    bm25, clauses = get_index()
    scores = bm25.get_scores(tokenize(text))

    ranked = sorted(range(len(clauses)), key=lambda i: scores[i], reverse=True)

    hits = []
    for i in ranked[:k]:
        if scores[i] <= 0:  # no matching words at all, so not a hit
            continue
        c = clauses[i]
        hits.append({
            "text": c["text"],
            "circular_no": c["circular_no"],
            "date": c["date"],
            "file": c["file"],
            "page": c["page"],
            "score": float(scores[i]),
        })
    return hits