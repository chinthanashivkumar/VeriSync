"""Stage 4: Isolated official-source verification fallback (not wired to UI/pipeline)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.official_pdf_fetcher import (
    DEFAULT_CORPUS_DIR,
    DEFAULT_OFFICIAL_CIRCULARS_DIR,
    _build_hits,
    _load_manifest,
    _resolve_manifest_entry,
    download_and_parse_official_pdf,
)
from core.official_source_checker import discover_official_candidates, is_approved_vtu_url
from core.parser import parse_pdf
from core.verifier import verify

_PARSED_PDF_CACHE: Dict[Tuple[str, int, int], List[Dict[str, Any]]] = {}


def _parse_pdf_cached(pdf_path: Path) -> List[Dict[str, Any]]:
    st = pdf_path.stat()
    key = (str(pdf_path), st.st_size, st.st_mtime_ns)
    if key in _PARSED_PDF_CACHE:
        return _PARSED_PDF_CACHE[key]
    pages = parse_pdf(pdf_path)
    _PARSED_PDF_CACHE[key] = pages
    return pages


def _verify_tier2_cached_official_pdfs(
    claim: Dict[str, Any],
    verify_fn: Callable[[Dict[str, Any], List[Dict[str, Any]]], Dict[str, Any]],
    official_dir: Path,
    corpus_dir: Optional[Path] = None,
) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Tier 2: Check previously downloaded official PDFs in data/official_circulars/."""
    try:
        if not official_dir.is_dir():
            return None
        manifest = _load_manifest(official_dir)
        if not manifest:
            return None
    except Exception:
        return None

    c_dir = corpus_dir or DEFAULT_CORPUS_DIR
    c_no = str(claim.get("circular_no") or "").strip().lower()
    c_tail = c_no.rsplit("/", 1)[-1] if "/" in c_no else c_no
    q_tokens = {t for t in str(claim.get("raw_text") or "").lower().split() if len(t) >= 4}

    prepared: List[Tuple[int, int, str, Optional[str], List[Dict[str, Any]]]] = []
    for idx, (pdf_url, entry) in enumerate(manifest.items()):
        try:
            if not is_approved_vtu_url(pdf_url):
                continue
            cached_path = _resolve_manifest_entry(entry, official_dir, c_dir)
            if cached_path is None:
                continue
            pages = _parse_pdf_cached(cached_path)
            cached_hits = _build_hits(
                pages,
                cached_path.name,
                pdf_url,
                None,
                None,
            )
            if not cached_hits:
                continue
            joined = " ".join(str(h.get("text") or "") for h in cached_hits).lower()
            score = 0
            if c_no and c_no in joined:
                score += 10
            elif c_tail and len(c_tail) >= 2 and c_tail in joined:
                score += 5
            if q_tokens:
                score += sum(1 for tok in q_tokens if tok in joined)
            source_url = entry.get("source_url") if isinstance(entry, dict) else None
            prepared.append((-score, idx, pdf_url, source_url, cached_hits))
        except Exception:
            continue

    prepared.sort(key=lambda item: (item[0], item[1]))
    for _, _, pdf_url, source_url, cached_hits in prepared:
        try:
            cached_result = verify_fn(claim, cached_hits)
            if cached_result.get("result") in {"supports", "contradicts"}:
                return cached_result, {
                    "used_official_fallback": True,
                    "official_source_url": source_url,
                    "official_pdf_url": pdf_url,
                    "official_page": cached_result.get("page"),
                }
        except Exception:
            continue
    return None


def verify_with_official_fallback(
    claim: Dict[str, Any],
    existing_hits: List[Dict[str, Any]],
    discover_fn: Callable[[Dict[str, Any]], List[Dict[str, Any]]] = discover_official_candidates,
    fetch_fn: Callable[..., List[Dict[str, Any]]] = download_and_parse_official_pdf,
    verify_fn: Callable[[Dict[str, Any], List[Dict[str, Any]]], Dict[str, Any]] = verify,
    official_dir: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Three-tier verification: 1) existing corpus, 2) data/official_circulars/, 3) live VTU.

    Returns (five_key_verifier_result, provenance_metadata).
    """
    base_result = verify_fn(claim, existing_hits)
    if base_result.get("result") != "not_found":
        return base_result, {
            "used_official_fallback": False,
            "official_source_url": None,
            "official_pdf_url": None,
            "official_page": None,
        }

    tier2_match = _verify_tier2_cached_official_pdfs(
        claim,
        verify_fn,
        official_dir or DEFAULT_OFFICIAL_CIRCULARS_DIR,
    )
    if tier2_match is not None:
        return tier2_match

    try:
        candidates = discover_fn(claim) or []
    except Exception:
        return base_result, {
            "used_official_fallback": False,
            "official_source_url": None,
            "official_pdf_url": None,
            "official_page": None,
        }
    seen_urls: set[str] = set()
    for cand in candidates:
        pdf_url = cand.get("pdf_url")
        if not pdf_url or pdf_url in seen_urls:
            continue
        seen_urls.add(pdf_url)

        official_hits = fetch_fn(
            pdf_url,
            circular_no=None,
            date=cand.get("date"),
            source_url=cand.get("source_url"),
        )
        if not official_hits:
            continue

        official_result = verify_fn(claim, official_hits)
        if official_result.get("result") != "not_found":
            return official_result, {
                "used_official_fallback": True,
                "official_source_url": cand.get("source_url"),
                "official_pdf_url": pdf_url,
                "official_page": official_result.get("page"),
            }

    return base_result, {
        "used_official_fallback": bool(candidates),
        "official_source_url": None,
        "official_pdf_url": None,
        "official_page": None,
    }
