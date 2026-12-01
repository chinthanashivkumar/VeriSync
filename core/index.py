"""
Module: core/index.py
Owner: P2 (index/search/evaluation)

Purpose:
Build and maintain hybrid indices (ChromaDB vector collection + BM25 index)
for indexed VTU circular chunks.
"""
import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

# TODO [P2]: Dense embeddings via sentence-transformers + ChromaDB
# TODO [P2]: Persist indices to store/

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_clauses.json"

_cache = {}


STOP_WORDS = {"a", "an", "the", "to", "of", "on", "in", "is", "are", "at",
              "for", "and", "or", "be", "will", "by", "from", "with", "all"}


def tokenize(text):
    """Lowercase, keep letters and digits, drop stop words."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOP_WORDS]


def load_clauses(path=DATA_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_index(clauses):
    return BM25Okapi([tokenize(c["text"]) for c in clauses])


def get_index():
    """Build the index once, then reuse it on every search."""
    if "index" not in _cache:
        clauses = load_clauses()
        _cache["index"] = (build_index(clauses), clauses)
    return _cache["index"]