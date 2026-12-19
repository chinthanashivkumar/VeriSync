"""Stage 3: Safe streaming download and parsing of approved official VTU PDFs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import httpx

from core.official_source_checker import is_approved_vtu_url
from core.parser import parse_pdf

MAX_PDF_BYTES = 25 * 1024 * 1024  # 26,214,400 bytes
REQUEST_TIMEOUT_SECONDS = 15.0
CHUNK_SIZE = 64 * 1024
_PDF_MAGIC = b"%PDF-"
_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OFFICIAL_CIRCULARS_DIR = _REPO_ROOT / "data" / "official_circulars"
DEFAULT_CORPUS_DIR = _REPO_ROOT / "data" / "circulars"
_MANIFEST_NAME = ".manifest.json"


def _safe_filename(url: str) -> str:
    name = urlparse(url).path.rsplit("/", 1)[-1] or "official.pdf"
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name)


def _load_manifest(target_dir: Path) -> Dict[str, Any]:
    manifest_path = target_dir / _MANIFEST_NAME
    if not manifest_path.is_file():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): v for k, v in data.items() if isinstance(v, (str, dict))}
    except (OSError, ValueError):
        pass
    return {}


def _save_manifest(target_dir: Path, manifest: Dict[str, Any]) -> None:
    manifest_path = target_dir / _MANIFEST_NAME
    fd, tmp_name = tempfile.mkstemp(dir=target_dir, prefix=".manifest_", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, sort_keys=True)
        os.replace(tmp_path, manifest_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _is_valid_cached_pdf(path: Path) -> bool:
    try:
        if not path.is_file():
            return False
        size = path.stat().st_size
        if size <= 0 or size > MAX_PDF_BYTES:
            return False
        with open(path, "rb") as fh:
            return fh.read(len(_PDF_MAGIC)) == _PDF_MAGIC
    except OSError:
        return False


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK_SIZE), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_manifest_entry(entry: Any, official_dir: Path, corpus_dir: Path) -> Optional[Path]:
    if isinstance(entry, str):
        if not entry or Path(entry).name != entry:
            return None
        resolved_dir = official_dir.resolve()
        candidate = (official_dir / entry).resolve()
        if candidate.parent != resolved_dir or not _is_valid_cached_pdf(candidate):
            return None
        return candidate
    if isinstance(entry, dict) and entry.get("source") != "corpus":
        fname = entry.get("file")
        if not isinstance(fname, str) or not fname or Path(fname).name != fname:
            return None
        resolved_dir = official_dir.resolve()
        candidate = (official_dir / fname).resolve()
        if candidate.parent != resolved_dir or not _is_valid_cached_pdf(candidate):
            return None
        return candidate
    if isinstance(entry, dict) and entry.get("source") == "corpus":
        fname = entry.get("file")
        expected_hash = entry.get("sha256")
        if not isinstance(fname, str) or not fname or Path(fname).name != fname:
            return None
        resolved_corpus = corpus_dir.resolve()
        candidate = (corpus_dir / fname).resolve()
        if candidate.parent != resolved_corpus or not _is_valid_cached_pdf(candidate):
            return None
        if expected_hash and _sha256_file(candidate) != expected_hash:
            return None
        return candidate
    return None


def _find_corpus_duplicate(tmp_hash: str, corpus_dir: Path) -> Optional[Path]:
    if not corpus_dir.is_dir():
        return None
    for pdf_path in sorted(corpus_dir.glob("*.pdf")):
        if pdf_path.is_file() and _sha256_file(pdf_path) == tmp_hash:
            return pdf_path
    return None


def _resolve_dest_filename(target_dir: Path, pdf_url: str, manifest: Dict[str, Any]) -> str:
    existing = manifest.get(pdf_url)
    if isinstance(existing, str):
        return existing
    base = _safe_filename(pdf_url)
    used_names = {v for v in manifest.values() if isinstance(v, str)}
    if base not in used_names and not (target_dir / base).exists():
        return base
    stem = Path(base).stem
    suffix = Path(base).suffix or ".pdf"
    url_hash = hashlib.sha256(pdf_url.encode("utf-8")).hexdigest()[:8]
    return f"{stem}__{url_hash}{suffix}"


def _build_hits(
    pages: List[Dict[str, Any]],
    fallback_name: str,
    pdf_url: str,
    circular_no: Optional[str],
    date: Optional[str],
) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    for p in pages:
        text = (p.get("text") or "").strip()
        if not text:
            continue
        hits.append({
            "text": text,
            "circular_no": circular_no,
            "date": date,
            "file": fallback_name,
            "page": p.get("page", 1),
            "score": 1.0,
            "source_url": pdf_url,
        })
    return hits


def download_and_parse_official_pdf(
    pdf_url: str,
    circular_no: Optional[str] = None,
    date: Optional[str] = None,
    cache_dir: Optional[Path] = None,
    client: Optional[httpx.Client] = None,
    corpus_dir: Optional[Path] = None,
    source_url: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Stream-download an approved VTU PDF (<= 25 MB), store permanently, and extract page-wise hits."""
    if not is_approved_vtu_url(pdf_url):
        return []

    target_dir = cache_dir or DEFAULT_OFFICIAL_CIRCULARS_DIR
    c_dir = corpus_dir or DEFAULT_CORPUS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest(target_dir)

    if pdf_url in manifest:
        cached_path = _resolve_manifest_entry(manifest[pdf_url], target_dir, c_dir)
        if cached_path is not None:
            try:
                pages = parse_pdf(cached_path)
                return _build_hits(pages, cached_path.name, pdf_url, circular_no, date)
            except Exception:
                pass

    dest_name = _resolve_dest_filename(target_dir, pdf_url, manifest)
    dest_path = target_dir / dest_name

    own_client = client is None
    http = client or httpx.Client(
        timeout=REQUEST_TIMEOUT_SECONDS,
        follow_redirects=False,
        headers={"User-Agent": "VeriSync-OfficialPDFFetcher/1.0"},
    )
    fd, tmp_name = tempfile.mkstemp(dir=target_dir, prefix=".tmp_", suffix=".pdf")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        try:
            with http.stream("GET", pdf_url) as resp:
                if resp.status_code != 200:
                    return []
                ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                if ctype and ctype not in {
                    "application/pdf",
                    "application/x-pdf",
                    "binary/octet-stream",
                    "application/octet-stream",
                }:
                    return []

                total = 0
                magic_checked = False
                with open(tmp_path, "wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=CHUNK_SIZE):
                        if not chunk:
                            continue
                        if not magic_checked:
                            if not chunk.startswith(_PDF_MAGIC):
                                raise ValueError("Missing %PDF- magic bytes")
                            magic_checked = True
                        total += len(chunk)
                        if total > MAX_PDF_BYTES:
                            raise ValueError("PDF exceeds 25 MB limit")
                        fh.write(chunk)
                if not magic_checked or total == 0:
                    raise ValueError("Empty or invalid PDF")
        except (httpx.HTTPError, ValueError, OSError):
            return []

        try:
            pages = parse_pdf(tmp_path)
        except Exception:
            return []

        tmp_hash = _sha256_file(tmp_path)
        corpus_match = _find_corpus_duplicate(tmp_hash, c_dir)
        if corpus_match is not None:
            manifest[pdf_url] = {
                "source": "corpus",
                "file": corpus_match.name,
                "sha256": tmp_hash,
            }
            _save_manifest(target_dir, manifest)
            return _build_hits(pages, corpus_match.name, pdf_url, circular_no, date)

        os.replace(tmp_path, dest_path)
        if source_url and is_approved_vtu_url(source_url):
            manifest[pdf_url] = {"file": dest_name, "source_url": source_url}
        else:
            manifest[pdf_url] = dest_name
        _save_manifest(target_dir, manifest)
        return _build_hits(pages, dest_name, pdf_url, circular_no, date)
    finally:
        tmp_path.unlink(missing_ok=True)
        if own_client:
            http.close()
