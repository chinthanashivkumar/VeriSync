"""Official VTU source discovery (Stage 2: discovery & metadata only).

Discovers candidate circular PDFs from approved VTU search and paginated
category pages without modifying the local 113-PDF corpus or returning verdicts.
"""

from __future__ import annotations

from html.parser import HTMLParser
import re
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple
from urllib.parse import quote_plus, urljoin, urlparse, urlunparse

import httpx

APPROVED_VTU_HOSTS = frozenset({"vtu.ac.in", "www.vtu.ac.in"})
CANDIDATE_CATEGORY_URLS = (
    "https://vtu.ac.in/en/category/examination/",
    "https://vtu.ac.in/en/category/administration/",
)
WP_SEARCH_BASE_URL = "https://vtu.ac.in/?s="
REQUEST_TIMEOUT_SECONDS = 15.0
MIN_REQUEST_INTERVAL_SECONDS = 3.0
MAX_ARCHIVE_PAGES = 10
CACHE_TTL_SECONDS = 300.0
MAX_PDF_BYTES = 25 * 1024 * 1024  # 25 MB

_DATE_RE = re.compile(
    r"\b(?:(20\d{2})-(\d{2})-(\d{2})|(\d{1,2})[./-](\d{1,2})[./-](20\d{2}))\b"
)
_STOPWORDS = frozenset({
    "vtu", "circular", "notification", "notice", "regarding", "dated",
    "date", "the", "for", "and", "of", "to", "in", "on", "with", "under",
})

_PAGE_CACHE: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}


def clear_discovery_cache() -> None:
    """Clear the in-memory discovery metadata cache."""
    _PAGE_CACHE.clear()


def is_approved_vtu_url(url: str) -> bool:
    """Return True only for HTTPS URLs whose exact hostname is an approved VTU host."""
    if not isinstance(url, str) or not url.strip():
        return False
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() != "https":
        return False
    host = (parsed.hostname or "").lower()
    return host in APPROVED_VTU_HOSTS


def validate_pdf_response(
    headers: Mapping[str, str],
    content_length: Optional[int] = None,
) -> bool:
    """Validate that an HTTP response is a PDF within MAX_PDF_BYTES."""
    lower_headers = {str(k).lower(): str(v) for k, v in headers.items()}
    ctype = lower_headers.get("content-type", "").split(";")[0].strip().lower()
    if ctype and ctype not in {"application/pdf", "application/x-pdf", "binary/octet-stream"}:
        return False
    size = content_length
    if size is None and "content-length" in lower_headers:
        try:
            size = int(lower_headers["content-length"])
        except ValueError:
            return False
    if size is not None and (size <= 0 or size > MAX_PDF_BYTES):
        return False
    return True


def _normalize_date(text: str) -> Optional[str]:
    m = _DATE_RE.search(text or "")
    if not m:
        return None
    y1, m1, d1, d2, m2, y2 = m.groups()
    y, mo, d = (int(y1), int(m1), int(d1)) if y1 else (int(y2), int(m2), int(d2))
    if 1 <= mo <= 12 and 1 <= d <= 31:
        return f"{y:04d}-{mo:02d}-{d:02d}"
    return None


def build_wp_search_urls(claim: Dict[str, Any]) -> List[str]:
    """Build deduplicated VTU WordPress search URLs (subject keywords first, circular_no fallback)."""
    if not isinstance(claim, dict):
        return []
    urls: List[str] = []
    kw_src = " ".join(str(claim.get(k) or "") for k in ("event", "exam")).lower()
    kws = [t for t in re.findall(r"[a-z0-9]{3,}", kw_src) if t not in _STOPWORDS]
    if not kws and claim.get("raw_text"):
        raw = " ".join(str(claim.get("raw_text") or "").split())
        raw_clean = re.sub(r"\bdated?\s+\d{1,2}\s+[a-z]{3,9}\s+\d{4}\b", " ", raw, flags=re.IGNORECASE)
        framing = {"concerns", "regarding", "announces", "states", "notifies", "circular", "dated", "about", "pertaining", "respect", "subject"}
        kws = [t for t in re.findall(r"[a-z]{4,}", raw_clean.lower()) if t not in _STOPWORDS and t not in framing][:5]
    if kws:
        q = " ".join(kws[:5])[:80].strip()
        if q:
            urls.append(f"{WP_SEARCH_BASE_URL}{quote_plus(q)}")

    raw = " ".join(str(claim.get("raw_text") or "").split())
    combined_low = f"{kw_src} {raw.lower()}"
    if any(p in combined_low for p in ("last working day", "academic calendar")) or (
        "semester" in combined_low and "ug" in combined_low
    ):
        ay_m = re.search(r"\b(20\d{2}-\d{2})\b", raw)
        ay = ay_m.group(1) if ay_m else "2026-27"
        extra_queries = [
            f"I Semester UG academic calendar {ay}",
            "last working day I Semester UG",
            f"revised academic calendar UG {ay}",
        ]
        for eq in extra_queries:
            norm_eq = " ".join(eq.split())
            u_eq = f"{WP_SEARCH_BASE_URL}{quote_plus(norm_eq)}"
            if u_eq not in urls:
                urls.append(u_eq)

    circ = str(claim.get("circular_no") or "").strip()
    if circ:
        tail = circ.rsplit("/", 1)[-1].strip() if "/" in circ else circ
        q_circ = tail if len(tail) >= 2 and any(ch.isdigit() for ch in tail) else circ
        u_circ = f"{WP_SEARCH_BASE_URL}{quote_plus(q_circ)}"
        if u_circ not in urls:
            urls.append(u_circ)
    return urls


def build_wp_search_url(claim: Dict[str, Any]) -> Optional[str]:
    """Build an approved VTU WordPress search URL from circular_no or keywords."""
    if not isinstance(claim, dict):
        return None
    circ = str(claim.get("circular_no") or "").strip()
    if circ:
        tail = circ.rsplit("/", 1)[-1].strip() if "/" in circ else circ
        query = tail if len(tail) >= 2 and any(ch.isdigit() for ch in tail) else circ
    else:
        kw_src = " ".join(str(claim.get(k) or "") for k in ("event", "exam")).lower()
        kws = [t for t in re.findall(r"[a-z0-9]{3,}", kw_src) if t not in _STOPWORDS]
        if not kws:
            raw = " ".join(str(claim.get("raw_text") or "").split())
            kws = [t for t in re.findall(r"[a-z0-9]{3,}", raw.lower()) if t not in _STOPWORDS][:6]
        query = " ".join(kws[:6])[:80].strip()
    if not query:
        return None
    return f"{WP_SEARCH_BASE_URL}{quote_plus(query)}"


def _has_next_page(html: str, current_page: int) -> bool:
    return bool(re.search(rf"/page/{current_page + 1}/?", html or "", re.IGNORECASE))


class _VTUCategoryParser(HTMLParser):
    """Minimal fault-tolerant parser for VTU category archive links."""

    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.links: List[Dict[str, str]] = []
        self._in_a = False
        self._current_href = ""
        self._current_text: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        if tag.lower() == "a":
            attr_map = dict(attrs)
            href = (attr_map.get("href") or "").strip()
            if href:
                self._in_a = True
                self._current_href = urljoin(self.base_url, href)
                self._current_text = []

    def handle_data(self, data: str) -> None:
        if self._in_a and data:
            self._current_text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._in_a:
            title = " ".join("".join(self._current_text).split())
            self.links.append({"href": self._current_href, "title": title})
            self._in_a = False
            self._current_href = ""
            self._current_text = []

    def close(self) -> None:
        super().close()
        if self._in_a:
            title = " ".join("".join(self._current_text).split())
            self.links.append({"href": self._current_href, "title": title})
            self._in_a = False


def extract_candidates_from_html(
    html: str,
    source_page_url: str,
) -> List[Dict[str, Any]]:
    """Extract approved VTU PDF candidates from category/search HTML."""
    if not isinstance(html, str) or not html.strip():
        return []
    parser = _VTUCategoryParser(source_page_url)
    try:
        parser.feed(html)
        parser.close()
    except Exception:
        return []

    seen: set[str] = set()
    candidates: List[Dict[str, Any]] = []
    for item in parser.links:
        href = item["href"]
        if href in seen:
            continue
        if not is_approved_vtu_url(href):
            continue
        if not urlparse(href).path.lower().endswith(".pdf"):
            continue
        seen.add(href)
        title = item["title"] or urlparse(href).path.rsplit("/", 1)[-1]
        candidates.append({
            "title": title,
            "date": _normalize_date(title) or _normalize_date(href),
            "pdf_url": href,
            "source_url": source_page_url,
        })
    return candidates


def _dedupe_candidates(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deduplicate by normalized pdf_url, preferring richer title/date metadata."""
    by_url: Dict[str, Dict[str, Any]] = {}
    for cand in candidates:
        url = (cand.get("pdf_url") or "").strip()
        if not url:
            continue
        p = urlparse(url)
        norm_url = urlunparse((p.scheme.lower(), p.netloc.lower(), p.path, p.params, p.query, ""))
        existing = by_url.get(norm_url)
        if existing is None:
            by_url[norm_url] = cand
            continue
        existing_score = (1 if existing.get("date") else 0) + len(existing.get("title") or "")
        new_score = (1 if cand.get("date") else 0) + len(cand.get("title") or "")
        if new_score > existing_score:
            by_url[norm_url] = cand
    return list(by_url.values())


def match_candidates(
    claim: Dict[str, Any],
    candidates: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Rank and filter candidates by circular_no, date, and meaningful keywords."""
    if not isinstance(claim, dict) or not candidates:
        return []

    circ = re.sub(r"\s+", "", str(claim.get("circular_no") or "")).lower()
    circ_tail = circ.rsplit("/", 1)[-1] if "/" in circ else circ
    claim_dates = {
        str(d).strip()
        for d in (claim.get("notice_date"), claim.get("new_date"))
        if d
    }
    kw_source = " ".join(str(claim.get(k) or "") for k in ("event", "exam")).lower()
    keywords = {
        tok for tok in re.findall(r"[a-z0-9]{3,}", kw_source)
        if tok not in _STOPWORDS
    }
    if not keywords and claim.get("raw_text"):
        raw_clean = re.sub(r"\bdated?\s+\d{1,2}\s+[a-z]{3,9}\s+\d{4}\b", " ", str(claim.get("raw_text") or ""), flags=re.IGNORECASE)
        keywords = {
            tok for tok in re.findall(r"[a-z]{4,}", raw_clean.lower())
            if tok not in _STOPWORDS
        }

    claim_scope_low = f"{kw_source} {str(claim.get('raw_text') or '').lower()}"
    wants_ug = bool(re.search(r"\bug\b", claim_scope_low))
    wants_sem1 = bool(re.search(r"\b(?:i|1st|first)\s+sem(?:ester)?\b", claim_scope_low))

    scored: List[tuple[int, int, int, tuple[int, int], int, Dict[str, Any]]] = []
    for cand in _dedupe_candidates(candidates):
        hay = f"{cand.get('title', '')} {cand.get('pdf_url', '')}".lower()
        hay_compact = re.sub(r"\s+", "", hay)
        score = 0
        if circ and circ in hay_compact:
            score += 10
        elif circ_tail and len(circ_tail) >= 2 and circ_tail in hay_compact:
            score += 5
        if cand.get("date") and cand["date"] in claim_dates:
            score += 4
        if keywords:
            matched_kw = sum(1 for kw in keywords if kw in hay)
            if matched_kw >= 2 or (len(keywords) == 1 and matched_kw == 1):
                score += matched_kw

        prog_align = 0
        if wants_ug:
            has_ug = bool(re.search(r"\bug\b", hay))
            has_pg = bool(re.search(r"\bpg\b", hay))
            if has_ug:
                prog_align = 1
            elif has_pg:
                prog_align = -1

        sem_align = 0
        if wants_sem1:
            has_sem1 = bool(re.search(r"\b(?:i|1st|first)\s*[-]?\s*sem(?:ester)?\b", hay))
            has_other_sem = bool(
                re.search(r"\b(?:ii|iii|iv|v|vi|vii|viii|2nd|3rd|4th|5th|6th|7th|8th)\b", hay)
            )
            if has_sem1:
                sem_align = 1
            elif has_other_sem:
                sem_align = -1

        ym_candidates = [(0, 0)]
        for url_part in (cand.get("pdf_url", ""), cand.get("source_url", "")):
            for y_s, m_s in re.findall(r"/(20\d{2})/(\d{2})/", str(url_part)):
                m_int = int(m_s)
                if 1 <= m_int <= 12:
                    ym_candidates.append((int(y_s), m_int))
        ym_tuple = max(ym_candidates)
        rev_hay = f"{cand.get('title', '')} {cand.get('pdf_url', '')} {cand.get('source_url', '')}".lower()
        has_revision = 1 if re.search(r"\b(re-?revised|revised|modified|supersedes)\b", rev_hay) else 0
        if score > 0:
            scored.append((prog_align, sem_align, score, ym_tuple, has_revision, cand))

    scored.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4]), reverse=True)
    return [item[5] for item in scored]


def _fetch_page(
    url: str,
    http: httpx.Client,
    sleep_fn: Callable[[float], None],
    clock_fn: Callable[[], float],
    req_state: Dict[str, int],
    cache_ttl: float,
) -> Optional[Tuple[List[Dict[str, Any]], bool]]:
    now = clock_fn()
    cached = _PAGE_CACHE.get(url)
    if cached is not None and (now - cached[0]) < cache_ttl:
        return cached[1], False

    if req_state["count"] > 0:
        sleep_fn(MIN_REQUEST_INTERVAL_SECONDS)
    req_state["count"] += 1

    try:
        resp = http.get(url)
        if resp.status_code != 200:
            return None
        text = resp.text
        cands = extract_candidates_from_html(text, url)
        if text.strip():
            _PAGE_CACHE[url] = (clock_fn(), cands)
        return cands, _has_next_page(text, req_state.get("page", 1))
    except httpx.HTTPError:
        return None


def _extract_post_links(
    html: str,
    source_url: str,
    claim: Optional[Dict[str, Any]] = None,
) -> List[Tuple[str, str]]:
    """Extract and rank approved VTU post/article links (non-PDF) from listing HTML."""
    if not html:
        return []
    articles = re.findall(r"<article\b[^>]*>.*?</article>", html, re.IGNORECASE | re.DOTALL)
    search_html = "\n".join(articles) if articles else html

    q_src = " ".join(str((claim or {}).get(k) or "") for k in ("circular_no", "event", "exam", "raw_text")).lower()
    q_tokens = [t for t in re.findall(r"[a-z]{3,}", q_src) if t not in _STOPWORDS]

    seen: set[str] = set()
    scored: List[Tuple[int, str, str]] = []
    for m in re.finditer(r'<a\b[^>]*href=["\']([^"\']+)["\'][^>]*>(.*?)</a>', search_html, re.IGNORECASE | re.DOTALL):
        href, raw_text = m.group(1).strip(), re.sub(r"<[^>]+>", " ", m.group(2)).strip()
        full_url = urljoin(source_url, href)
        if not is_approved_vtu_url(full_url):
            continue
        low = full_url.lower()
        if low.endswith(".pdf") or any(
            x in low for x in ("/category/", "/page/", "/tag/", "/author/", "/wp-content/", "/wp-login", "/feed", "#")
        ):
            continue
        norm = full_url.split("#", 1)[0]
        if norm in seen or norm == source_url.split("#", 1)[0]:
            continue
        seen.add(norm)
        title = " ".join(raw_text.split())
        haystack = f"{title} {norm}".lower()
        score = sum(1 for tok in q_tokens if tok in haystack)
        scored.append((score, norm, title))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [(norm, title) for _, norm, title in scored]


def discover_official_candidates(
    claim: Dict[str, Any],
    category_urls: Iterable[str] = CANDIDATE_CATEGORY_URLS,
    client: Optional[httpx.Client] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    max_pages: int = MAX_ARCHIVE_PAGES,
    use_wp_search: bool = True,
    cache_ttl: float = CACHE_TTL_SECONDS,
    clock_fn: Callable[[], float] = time.monotonic,
    max_post_pages: int = 6,
    discovery_budget_seconds: Optional[float] = 20.0,
) -> List[Dict[str, Any]]:
    """Search VTU WordPress search + paginated archives and return ranked candidates."""
    all_candidates: List[Dict[str, Any]] = []
    start_time = clock_fn()
    own_client = client is None
    http = client or httpx.Client(
        timeout=REQUEST_TIMEOUT_SECONDS,
        follow_redirects=False,
        headers={"User-Agent": "VeriSync-OfficialSourceChecker/1.0"},
    )
    req_state: Dict[str, int] = {"count": 0, "page": 1}
    try:
        if use_wp_search:
            wp_url = build_wp_search_url(claim)
            if wp_url and is_approved_vtu_url(wp_url):
                res = _fetch_page(wp_url, http, sleep_fn, clock_fn, req_state, cache_ttl)
                if res is not None:
                    all_candidates.extend(res[0])

        wp_matched = match_candidates(claim, all_candidates)
        need_archive_crawl = (
            not wp_matched
            or (bool(claim.get("notice_date")) and not any(c.get("date") for c in wp_matched))
        )
        if need_archive_crawl:
            eff_max_pages = min(max_pages, 2) if use_wp_search else max_pages
            for base_url in category_urls:
                if not is_approved_vtu_url(base_url):
                    continue
                base = base_url.rstrip("/") + "/"
                for page_num in range(1, max(1, min(eff_max_pages, MAX_ARCHIVE_PAGES)) + 1):
                    if discovery_budget_seconds is not None and (clock_fn() - start_time) >= discovery_budget_seconds:
                        break
                    page_url = base if page_num == 1 else f"{base}page/{page_num}/"
                    req_state["page"] = page_num
                    res = _fetch_page(page_url, http, sleep_fn, clock_fn, req_state, cache_ttl)
                    if res is None:
                        break
                    cands, has_next = res
                    all_candidates.extend(cands)
                    if not has_next:
                        break

        if max_post_pages > 0 and not match_candidates(claim, all_candidates) and use_wp_search:
            # Follow top-ranked intermediate VTU post pages across subject + circular_no queries
            seen_posts: set[str] = set()
            post_links: List[Tuple[str, str]] = []
            for wp_url in build_wp_search_urls(claim):
                if discovery_budget_seconds is not None and (clock_fn() - start_time) >= discovery_budget_seconds:
                    break
                if not is_approved_vtu_url(wp_url):
                    continue
                try:
                    resp = http.get(wp_url)
                    if resp.status_code == 200:
                        for p_url, p_title in _extract_post_links(resp.text, wp_url, claim):
                            norm_p = p_url.rstrip("/").lower()
                            if norm_p not in seen_posts:
                                seen_posts.add(norm_p)
                                post_links.append((p_url, p_title))
                except Exception:
                    pass
            for post_url, post_title in post_links[:max_post_pages]:
                if discovery_budget_seconds is not None and (clock_fn() - start_time) >= discovery_budget_seconds:
                    break
                res = _fetch_page(post_url, http, sleep_fn, clock_fn, req_state, cache_ttl)
                if res is not None:
                    for c in res[0]:
                        if post_title and c.get("title", "").lower().endswith(".pdf"):
                            c["title"] = f"{post_title} ({c['title']})"
                    all_candidates.extend(res[0])
    finally:
        if own_client:
            http.close()

    return match_candidates(claim, all_candidates)
