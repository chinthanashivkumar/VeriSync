"""Stage 4: Isolated official-source verification fallback (not wired to UI/pipeline)."""

from __future__ import annotations

import hashlib
import logging
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse, urlunparse

logger = logging.getLogger(__name__)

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

    actual_sha: Optional[str] = None
    parsed_json: Optional[Path] = None
    if pdf_path.parent == DEFAULT_CORPUS_DIR:
        import hashlib as _hashlib
        import json as _json
        import os as _os

        actual_sha = _hashlib.sha256(pdf_path.read_bytes()).hexdigest().lower()
        parsed_json = Path("store/parsed") / f"{pdf_path.stem}.json"
        if parsed_json.is_file():
            try:
                raw_data = _json.loads(parsed_json.read_text(encoding="utf-8"))
                if (
                    isinstance(raw_data, dict)
                    and str(raw_data.get("pdf_sha256") or "").strip().lower() == actual_sha
                    and isinstance(raw_data.get("pages"), list)
                    and raw_data["pages"]
                ):
                    _PARSED_PDF_CACHE[key] = raw_data["pages"]
                    return raw_data["pages"]
            except Exception:
                pass

    pages = parse_pdf(pdf_path)
    _PARSED_PDF_CACHE[key] = pages
    if parsed_json is not None and actual_sha is not None and pages:
        try:
            import json as _json
            import os as _os

            parsed_json.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=parsed_json.parent,
                prefix=f".{pdf_path.stem}_",
                suffix=".tmp",
                delete=False,
            ) as tf:
                _json.dump({"pdf_sha256": actual_sha, "pages": pages}, tf)
                tmp_name = tf.name
            _os.replace(tmp_name, parsed_json)
        except Exception:
            pass
    return pages


def _normalize_pdf_url(url: Any) -> str:
    """Normalize scheme and hostname case while preserving path and query."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        p = urlparse(raw)
        if not p.scheme or not p.netloc:
            return raw.lower()
        return urlunparse((p.scheme.lower(), p.netloc.lower(), p.path, p.params, p.query, ""))
    except Exception:
        return raw.lower()


def _verify_tier2_cached_official_pdfs(
    claim: Dict[str, Any],
    verify_fn: Callable[[Dict[str, Any], List[Dict[str, Any]]], Dict[str, Any]],
    official_dir: Path,
    verified_urls_out: Optional[set[str]] = None,
    corpus_dir: Optional[Path] = None,
    authoritative_miss_out: Optional[List[bool]] = None,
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
    seen_sha256: set[str] = set()
    for idx, (pdf_url, entry) in enumerate(manifest.items()):
        try:
            if not is_approved_vtu_url(pdf_url):
                continue
            cached_path = _resolve_manifest_entry(entry, official_dir, c_dir)
            if cached_path is None:
                continue
            pages = _parse_pdf_cached(cached_path)
            content_sha = hashlib.sha256(
                "\n".join(str(p.get("text") or "") for p in (pages or [])).encode("utf-8", errors="ignore")
            ).hexdigest()
            if content_sha in seen_sha256:
                continue
            seen_sha256.add(content_sha)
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
            if isinstance(cached_result, dict) and cached_result.get("result") in {"supports", "contradicts", "not_found"}:
                if verified_urls_out is not None:
                    norm = _normalize_pdf_url(pdf_url)
                    if norm:
                        verified_urls_out.add(norm)
            if cached_result.get("result") in {"supports", "contradicts"}:
                return cached_result, {
                    "used_official_fallback": True,
                    "official_source_url": source_url,
                    "official_pdf_url": pdf_url,
                    "official_page": cached_result.get("page"),
                }
            if (
                authoritative_miss_out is not None
                and cached_result.get("result") == "not_found"
                and claim.get("circular_no")
                and claim.get("notice_date")
            ):
                from core.verifier import (
                    _circular_matches,
                    _extract_explicit_issue_dates,
                    _normalize_iso_date,
                )
                course_codes = re.findall(
                    r"\b\d[A-Z]{2,5}\d{2,4}\b",
                    str(claim.get("raw_text") or "").upper(),
                )
                notice_iso = _normalize_iso_date(claim.get("notice_date"))
                if course_codes and notice_iso:
                    for ch in cached_hits:
                        ch_text = str(ch.get("text") or "")
                        if (
                            _circular_matches(str(claim.get("circular_no")), ch)
                            and notice_iso in set(_extract_explicit_issue_dates(ch_text))
                            and any(code not in ch_text.upper() for code in course_codes)
                        ):
                            authoritative_miss_out.append(True)
                            break
            if authoritative_miss_out:
                break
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
    t0 = time.perf_counter()
    base_result = verify_fn(claim, existing_hits)
    logger.info("[P3 TIMING] tier1_verify=%.3fs result=%s", time.perf_counter() - t0, base_result.get("result"))
    if base_result.get("result") != "not_found":
        return base_result, {
            "used_official_fallback": False,
            "official_source_url": None,
            "official_pdf_url": None,
            "official_page": None,
        }

    resolved_dir = official_dir or DEFAULT_OFFICIAL_CIRCULARS_DIR
    seen_urls: set[str] = set()
    t2_start = time.perf_counter()
    authoritative_miss: List[bool] = []
    tier2_match = _verify_tier2_cached_official_pdfs(
        claim,
        verify_fn,
        resolved_dir,
        verified_urls_out=seen_urls,
        authoritative_miss_out=authoritative_miss,
    )
    logger.info("[P3 TIMING] tier2_verify=%.3fs matched=%s", time.perf_counter() - t2_start, tier2_match is not None)
    if tier2_match is not None:
        return tier2_match
    if authoritative_miss:
        logger.info("[P3 TIMING] tier3_skipped=True reason=authoritative_tier2_course_code_absent")
        return base_result, {
            "used_official_fallback": False,
            "official_source_url": None,
            "official_pdf_url": None,
            "official_page": None,
        }

    t3_disc_start = time.perf_counter()
    try:
        candidates = discover_fn(claim) or []
    except Exception as exc:
        logger.info("[P3 TIMING] tier3_discovery=%.3fs error=%s", time.perf_counter() - t3_disc_start, exc)
        return base_result, {
            "used_official_fallback": False,
            "official_source_url": None,
            "official_pdf_url": None,
            "official_page": None,
        }
    logger.info("[P3 TIMING] tier3_discovery=%.3fs candidates=%d", time.perf_counter() - t3_disc_start, len(candidates))

    for cand in candidates[:3]:
        pdf_url = cand.get("pdf_url")
        norm_url = _normalize_pdf_url(pdf_url)
        if not pdf_url or not norm_url or norm_url in seen_urls:
            continue
        seen_urls.add(norm_url)

        t_cand = time.perf_counter()
        if fetch_fn is download_and_parse_official_pdf:
            official_hits = fetch_fn(
                pdf_url,
                circular_no=None,
                date=cand.get("date"),
                cache_dir=resolved_dir,
                source_url=cand.get("source_url"),
            )
        else:
            official_hits = fetch_fn(
                pdf_url,
                circular_no=None,
                date=cand.get("date"),
                source_url=cand.get("source_url"),
            )
        if not official_hits:
            continue

        official_result = verify_fn(claim, official_hits)
        logger.info("[P3 TIMING] tier3_cand=%.3fs url=%s result=%s", time.perf_counter() - t_cand, pdf_url, official_result.get("result"))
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
