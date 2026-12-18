"""
Module: core/index.py
Owner: P2 (index/search/evaluation)

Purpose:
Build the search index from the real VTU circulars in data/circulars:
parse_pdf -> extract_metadata -> chunk_document, with parsed pages cached
in store/parsed so each PDF is processed only once. Also builds dense
(embedding) vectors for the clauses, cached in store/embeddings.npy.
"""
import json
import re
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from core.parser import parse_pdf
from core.metadata import extract_metadata
from core.chunker import chunk_document

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / "data" / "circulars"
PARSED_DIR = ROOT / "store" / "parsed"
EMB_PATH = ROOT / "store" / "embeddings.npy"
MODEL_NAME = "all-MiniLM-L6-v2"

STOP_WORDS = {"a", "an", "the", "to", "of", "on", "in", "is", "are", "at",
              "for", "and", "or", "be", "will", "by", "from", "with", "all"}

_cache = {}


def tokenize(text):
    """Lowercase, keep letters and digits, drop stop words."""
    words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return [w for w in words if w not in STOP_WORDS]


def _cache_path(pdf):
    return PARSED_DIR / (pdf.stem + ".json")


def get_pages(pdf):
    """Return parsed pages for one PDF, using the cache in store/parsed."""
    cache_file = _cache_path(pdf)
    stat = pdf.stat()
    stamp = {"size": stat.st_size, "mtime": int(stat.st_mtime)}

    if cache_file.exists():
        try:
            saved = json.loads(cache_file.read_text(encoding="utf-8"))
            if saved.get("stamp") == stamp:
                return saved["pages"]
        except (json.JSONDecodeError, KeyError):
            pass  # broken cache file, parse again

    pages = parse_pdf(pdf)

    if not any((p.get("text") or "").strip() for p in pages):
        return pages  # nothing was read, so don't cache it

    PARSED_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps({"stamp": stamp, "pages": pages}, ensure_ascii=False),
        encoding="utf-8",
    )
    return pages


def load_clauses():
    """Parse every real PDF and return a flat list of clause dicts."""
    pdfs = sorted(PDF_DIR.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in {PDF_DIR}")

    clauses, failed = [], []
    for n, pdf in enumerate(pdfs, 1):
        start = time.time()
        try:
            pages = get_pages(pdf)
            meta = extract_metadata(pages)
            chunks = chunk_document(pages, meta, file_name=pdf.name)
        except Exception as exc:  # one bad PDF must not stop the whole build
            failed.append((pdf.name, str(exc)))
            print(f"[{n}/{len(pdfs)}] FAILED {pdf.name}: {exc}", flush=True)
            continue

        for ch in chunks:
            text = (ch.get("text") or "").strip()
            if not text:
                continue
            clauses.append({
                "text": text,
                "circular_no": ch.get("circular_no", meta.get("circular_no")),
                "date": ch.get("date", meta.get("date")),
                "file": ch.get("file") or pdf.name,
                "page": ch.get("page", 1),
            })
        print(f"[{n}/{len(pdfs)}] {pdf.name}: {len(chunks)} chunks "
              f"({time.time() - start:.1f}s)", flush=True)

    if failed:
        print(f"\n{len(failed)} PDFs failed:", flush=True)
        for name, err in failed:
            print(f"  {name}: {err}", flush=True)
    return clauses


def build_index(clauses):
    return BM25Okapi([tokenize(c["text"]) for c in clauses])


def get_index():
    """Build the BM25 index once, then reuse it on every search."""
    if "index" not in _cache:
        clauses = load_clauses()
        if not clauses:
            raise RuntimeError("0 clauses were built. Check the parse errors above.")
        _cache["index"] = (build_index(clauses), clauses)
    return _cache["index"]


_model = None


def _get_model():
    """Load the sentence-transformer model once."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def get_embeddings():
    """Return (clause_vectors, model). Vectors are saved in store/ once."""
    if "emb" not in _cache:
        _, clauses = get_index()
        model = _get_model()
        if EMB_PATH.exists():
            emb = np.load(EMB_PATH)
        else:
            texts = [c["text"] for c in clauses]
            emb = model.encode(texts, normalize_embeddings=True,
                               show_progress_bar=False)
            EMB_PATH.parent.mkdir(parents=True, exist_ok=True)
            np.save(EMB_PATH, emb)
        if emb.shape[0] != len(clauses):
            raise RuntimeError("store/embeddings.npy does not match the clauses. "
                               "Delete it and run again.")
        _cache["emb"] = (emb, model)
    return _cache["emb"]


if __name__ == "__main__":
    # Run once to fill store/parsed:  python -m core.index
    _, built = get_index()
    print(f"\nDone. {len(built)} clauses indexed.")