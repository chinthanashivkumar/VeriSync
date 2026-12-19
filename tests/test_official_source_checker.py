"""Tests for Stage 2: core/official_source_checker.py (mocked HTML/HTTP only)."""

import httpx

from core.official_source_checker import (
    clear_discovery_cache,
    discover_official_candidates,
    extract_candidates_from_html,
    is_approved_vtu_url,
    match_candidates,
    validate_pdf_response,
)


def test_url_allowlist_accepts_vtu_and_rejects_deceptive_domains():
    assert is_approved_vtu_url("https://vtu.ac.in/wp-content/uploads/2026/08/870.pdf")
    assert is_approved_vtu_url("https://www.vtu.ac.in/en/category/examination/")
    assert not is_approved_vtu_url("http://vtu.ac.in/wp-content/uploads/870.pdf")
    assert not is_approved_vtu_url("https://vtu.ac.in.example.com/870.pdf")
    assert not is_approved_vtu_url("https://evil.com/vtu.ac.in/870.pdf")
    assert not is_approved_vtu_url("")


def test_extract_candidates_filters_external_and_handles_malformed_html():
    html = """
    <html><body>
      <a href="https://vtu.ac.in/wp-content/uploads/2026/08/870.pdf">Circular 870 dated 22-08-2026</a>
      <a href="https://vtu.ac.in.example.com/fake.pdf">Deceptive link</a>
      <a href="https://vtu.ac.in/en/category/examination/">Non-PDF link</a>
      <a href="/pdf/affiliation/4837.pdf">Relative VTU PDF
    """
    cands = extract_candidates_from_html(html, "https://vtu.ac.in/en/category/examination/")
    urls = [c["pdf_url"] for c in cands]
    assert "https://vtu.ac.in/wp-content/uploads/2026/08/870.pdf" in urls
    assert "https://vtu.ac.in/pdf/affiliation/4837.pdf" in urls
    assert "https://vtu.ac.in.example.com/fake.pdf" not in urls
    assert len(urls) == 2
    assert cands[0]["date"] == "2026-08-22"


def test_match_candidates_by_circular_date_and_irrelevant_rejection():
    cands = [
        {
            "title": "Circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22-08-2026",
            "date": "2026-08-22",
            "pdf_url": "https://vtu.ac.in/wp-content/uploads/2026/08/870.pdf",
            "source_url": "https://vtu.ac.in/en/category/examination/",
        },
        {
            "title": "Unrelated Tender Notice",
            "date": "2026-01-05",
            "pdf_url": "https://vtu.ac.in/wp-content/uploads/2026/01/tender.pdf",
            "source_url": "https://vtu.ac.in/en/category/administration/",
        },
    ]
    matched = match_candidates(
        {"circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870", "notice_date": "2026-08-22"},
        cands,
    )
    assert len(matched) == 1
    assert matched[0]["pdf_url"].endswith("870.pdf")


def test_validate_pdf_response_rejects_non_pdf_and_oversized():
    assert validate_pdf_response({"Content-Type": "application/pdf", "Content-Length": "1024"})
    assert not validate_pdf_response({"Content-Type": "text/html", "Content-Length": "1024"})
    assert not validate_pdf_response({"Content-Type": "application/pdf", "Content-Length": "999999999"})


def test_discover_official_candidates_mocked_http_and_network_error():
    slept = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "examination" in str(request.url):
            return httpx.Response(
                200,
                text='<a href="https://vtu.ac.in/wp-content/uploads/2026/08/870.pdf">Circular 870 dated 22-08-2026</a>',
            )
        raise httpx.ConnectError("simulated network failure", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    res = discover_official_candidates(
        {"circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870", "notice_date": "2026-08-22"},
        client=client,
        sleep_fn=slept.append,
    )
    assert len(res) == 1
    assert res[0]["pdf_url"] == "https://vtu.ac.in/wp-content/uploads/2026/08/870.pdf"
    assert slept == [3.0, 3.0]


def test_wp_search_url_and_pagination_with_cache(monkeypatch):
    from core.official_source_checker import build_wp_search_url, clear_discovery_cache

    clear_discovery_cache()
    assert build_wp_search_url({"circular_no": "VTU/Exam/2026/870"}) == "https://vtu.ac.in/?s=870"

    requested = []
    slept = []
    now = [100.0]

    def handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        requested.append(u)
        if "?s=870" in u:
            return httpx.Response(200, text='<a href="https://vtu.ac.in/wp-content/uploads/2026/08/870.pdf">870</a>')
        if u.endswith("/examination/"):
            return httpx.Response(200, text='<a href="https://vtu.ac.in/en/category/examination/page/2/">Next</a>')
        if u.endswith("/examination/page/2/"):
            return httpx.Response(
                200,
                text='<a href="https://vtu.ac.in/wp-content/uploads/2026/08/870.pdf">Circular 870 dated 22-08-2026</a>',
            )
        return httpx.Response(200, text="<html></html>")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    res1 = discover_official_candidates(
        {"circular_no": "VTU/Exam/2026/870", "notice_date": "2026-08-22"},
        client=client,
        sleep_fn=slept.append,
        clock_fn=lambda: now[0],
    )
    assert len(res1) == 1
    assert res1[0]["date"] == "2026-08-22"  # richer metadata preferred on dedup
    assert len(requested) == 4  # ?s=870, exam p1, exam p2, admin p1 (early stop)
    assert slept == [3.0, 3.0, 3.0]

    # Cache hit within TTL: no new HTTP requests
    res2 = discover_official_candidates(
        {"circular_no": "VTU/Exam/2026/870", "notice_date": "2026-08-22"},
        category_urls=("https://vtu.ac.in/en/category/administration/",),
        client=client,
        sleep_fn=slept.append,
        clock_fn=lambda: now[0] + 10.0,
    )
    assert len(res2) == 1
    assert len(requested) == 4


def test_max_archive_pages_cap_and_ttl_expiry_and_redirect_rejection():
    from core.official_source_checker import CACHE_TTL_SECONDS, MAX_ARCHIVE_PAGES, clear_discovery_cache

    clear_discovery_cache()
    requested = []
    now = [1000.0]

    def handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        requested.append(u)
        if "redir" in u:
            return httpx.Response(302, headers={"Location": "https://evil.com/x.pdf"})
        if u.endswith("/examination/"):
            return httpx.Response(200, text='<a href="https://vtu.ac.in/en/category/examination/page/2/">Next</a>')
        for n in range(2, 12):
            if u.endswith(f"/page/{n}/"):
                return httpx.Response(
                    200,
                    text=f'<a href="https://vtu.ac.in/en/category/examination/page/{n+1}/">Next</a>'
                         f'<a href="https://vtu.ac.in/wp-content/uploads/2026/08/870.pdf">Circular 870</a>',
                )
        return httpx.Response(200, text="<html></html>")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    res = discover_official_candidates(
        {"circular_no": "VTU/Exam/2026/870"},
        category_urls=("https://vtu.ac.in/en/category/examination/",),
        client=client,
        use_wp_search=False,
        sleep_fn=lambda _: None,
        clock_fn=lambda: now[0],
    )
    assert len(res) == 1
    assert len(requested) == MAX_ARCHIVE_PAGES
    assert not any(u.endswith("/page/11/") for u in requested)

    # Advance past 300s TTL -> triggers fresh HTTP requests
    now[0] += CACHE_TTL_SECONDS + 1.0
    discover_official_candidates(
        {"circular_no": "VTU/Exam/2026/870"},
        category_urls=("https://vtu.ac.in/en/category/examination/",),
        client=client,
        use_wp_search=False,
        sleep_fn=lambda _: None,
        clock_fn=lambda: now[0],
    )
    assert len(requested) == 2 * MAX_ARCHIVE_PAGES

    # 302 redirect rejected and not cached
    before = len(requested)
    redir_res = discover_official_candidates(
        {"circular_no": "VTU/Exam/2026/870"},
        category_urls=("https://vtu.ac.in/en/category/redir/",),
        client=client,
        use_wp_search=False,
        sleep_fn=lambda _: None,
        clock_fn=lambda: now[0],
    )
    assert redir_res == []
    assert len(requested) == before + 1


def test_intermediate_post_page_discovery():
    def _handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if "/?s=" in u:
            return httpx.Response(
                200,
                text='<a href="https://vtu.ac.in/en/2026/10/minor-degree-notice/">Minor Degree Notification</a>',
            )
        if "/en/2026/10/minor-degree-notice/" in u:
            return httpx.Response(
                200,
                text='<a href="https://vtu.ac.in/wp-content/uploads/2026/10/minor.pdf">Minor Degree Notification 3608</a><a href="https://evil.com/x.pdf">Evil</a>',
            )
        return httpx.Response(200, text="<html></html>")

    c = httpx.Client(transport=httpx.MockTransport(_handler))
    cands = discover_official_candidates(
        {"circular_no": "3608", "raw_text": "Minor Degree Notification"},
        category_urls=[],
        client=c,
        sleep_fn=lambda _s: None,
        cache_ttl=0,
    )
    assert len(cands) == 1
    assert cands[0]["pdf_url"] == "https://vtu.ac.in/wp-content/uploads/2026/10/minor.pdf"
    assert cands[0]["source_url"] == "https://vtu.ac.in/en/2026/10/minor-degree-notice/"


def test_build_wp_search_url_raw_text_fallback():
    from core.official_source_checker import build_wp_search_url

    assert build_wp_search_url({"circular_no": "VTU/2026/870", "raw_text": "ignored"}) == "https://vtu.ac.in/?s=870"
    assert build_wp_search_url({"event": "Exam Postponed", "exam": "MCA", "raw_text": "ignored"}) == "https://vtu.ac.in/?s=exam+postponed+mca"
    assert build_wp_search_url({"circular_no": "", "raw_text": "Research Advisory Committee 2026"}) == "https://vtu.ac.in/?s=research+advisory+committee+2026"
    assert build_wp_search_url({"circular_no": "", "raw_text": "   "}) is None
    assert build_wp_search_url({"circular_no": "", "raw_text": ""}) is None
    long_url = build_wp_search_url({"raw_text": " ".join(["academic"] * 50)})
    assert long_url is not None and len(long_url) <= 110


def test_post_link_ranking_skips_nav_links():
    followed = []

    def _handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        followed.append(u)
        if "/?s=" in u:
            return httpx.Response(
                200,
                text=(
                    '<nav><a href="https://vtu.ac.in/en/about/">About</a>'
                    '<a href="https://vtu.ac.in/en/contact/">Contact</a></nav>'
                    '<article><a href="https://vtu.ac.in/en/2026/10/rac-guidelines/">Research Advisory Committee Guidelines</a></article>'
                ),
            )
        if "/rac-guidelines/" in u:
            return httpx.Response(
                200,
                text='<a href="https://vtu.ac.in/wp-content/uploads/2026/10/rac.pdf">Research Advisory Committee 2026</a>',
            )
        return httpx.Response(200, text="<html></html>")

    c = httpx.Client(transport=httpx.MockTransport(_handler))
    cands = discover_official_candidates(
        {"circular_no": "", "event": "Research Advisory Committee", "raw_text": "Research Advisory Committee 2026"},
        category_urls=[],
        client=c,
        sleep_fn=lambda _s: None,
        cache_ttl=0,
    )
    assert "https://vtu.ac.in/en/2026/10/rac-guidelines/" in followed
    assert "https://vtu.ac.in/en/about/" not in followed
    assert len(cands) == 1
    assert cands[0]["pdf_url"] == "https://vtu.ac.in/wp-content/uploads/2026/10/rac.pdf"


def test_match_candidates_rejects_single_generic_keyword_booklets():
    from core.official_source_checker import match_candidates

    claim = {"circular_no": "", "event": "Research Advisory Committee", "raw_text": "Research Advisory Committee 2026"}
    cands = [
        {"title": "Research Promotion Guidelines", "pdf_url": "https://vtu.ac.in/wp-content/uploads/2026/02/Research-Promotion-Guidelines.pdf", "source_url": "https://vtu.ac.in/en/category/examination/"},
        {"title": "Research Centres", "pdf_url": "https://vtu.ac.in/pdf/affiliation/research-centres.pdf", "source_url": "https://vtu.ac.in/?s=research"},
        {"title": "Research Advisory Committee Notification", "pdf_url": "https://vtu.ac.in/wp-content/uploads/2026/10/rac.pdf", "source_url": "https://vtu.ac.in/en/2026/10/rac/"},
    ]
    matched = match_candidates(claim, cands)
    assert len(matched) == 1
    assert matched[0]["pdf_url"] == "https://vtu.ac.in/wp-content/uploads/2026/10/rac.pdf"
    assert matched[0]["source_url"] == "https://vtu.ac.in/en/2026/10/rac/"


def test_post_title_preserved_when_pdf_link_text_is_filename():
    def _handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if "/?s=" in u:
            return httpx.Response(
                200,
                text='<article><a href="https://vtu.ac.in/2026/10/41720/">CIRCULAR - Constitution and verification of Research Advisory Committee</a></article>',
            )
        if "/2026/10/41720/" in u:
            return httpx.Response(
                200,
                text='<a href="https://vtu.ac.in/wp-content/uploads/2026/10/Circular-10082026165551.pdf">Circular-10082026165551.pdf</a>',
            )
        return httpx.Response(200, text="<html></html>")

    c = httpx.Client(transport=httpx.MockTransport(_handler))
    cands = discover_official_candidates(
        {"circular_no": "", "event": "Research Advisory Committee", "raw_text": "Research Advisory Committee 2026"},
        category_urls=[],
        client=c,
        sleep_fn=lambda _s: None,
        cache_ttl=0,
    )
    assert len(cands) == 1
    assert cands[0]["pdf_url"] == "https://vtu.ac.in/wp-content/uploads/2026/10/Circular-10082026165551.pdf"
    assert cands[0]["source_url"] == "https://vtu.ac.in/2026/10/41720/"


def test_framing_verbs_stripped_from_natural_language_search_query():
    from core.official_source_checker import build_wp_search_urls

    claim = {
        "circular_no": "VTU/BGM/Aca/Ph.D./2026-27/668",
        "event": None,
        "exam": None,
        "notice_date": "2026-10-08",
        "raw_text": "VTU Circular VTU/BGM/Aca/Ph.D./2026-27/668 dated 8 October 2026 concerns the constitution and verification of the Research Advisory Committee for Research Scholars.",
    }
    urls = build_wp_search_urls(claim)
    assert urls[0] == "https://vtu.ac.in/?s=constitution+verification+research+advisory+committee"
    assert urls[1] == "https://vtu.ac.in/?s=668"


def test_subject_query_first_with_circular_no_fallback():
    from core.official_source_checker import build_wp_search_urls

    claim = {
        "circular_no": "VTU/BGM/Aca/Ph.D./2026-27/668",
        "event": None,
        "exam": None,
        "notice_date": "2026-10-08",
        "raw_text": "VTU/BGM/Aca/Ph.D./2026-27/668 dated 8 OCT 2026 Constitution and Verification of Research Advisory Committee for Research Scholars",
    }
    urls = build_wp_search_urls(claim)
    assert len(urls) == 2
    assert "research" in urls[0] and "advisory" in urls[0] and "committee" in urls[0]
    assert urls[1] == "https://vtu.ac.in/?s=668"

    def _handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if "research" in u and "advisory" in u:
            return httpx.Response(200, text='<article><a href="https://vtu.ac.in/2026/10/41720/">CIRCULAR - Constitution and verification of Research Advisory Committee</a></article>')
        if "/2026/10/41720/" in u:
            return httpx.Response(200, text='<a href="https://vtu.ac.in/wp-content/uploads/2026/10/Circular-10082026165551.pdf">Circular-10082026165551.pdf</a>')
        return httpx.Response(200, text="<html></html>")

    c = httpx.Client(transport=httpx.MockTransport(_handler))
    cands = discover_official_candidates(claim, category_urls=[], client=c, sleep_fn=lambda _s: None, cache_ttl=0)
    assert len(cands) == 1
    assert cands[0]["pdf_url"] == "https://vtu.ac.in/wp-content/uploads/2026/10/Circular-10082026165551.pdf"
    assert cands[0]["source_url"] == "https://vtu.ac.in/2026/10/41720/"


def test_framing_verbs_stripped_from_natural_language_search_query():
    from core.official_source_checker import build_wp_search_urls

    claim = {
        "circular_no": "VTU/BGM/Aca/Ph.D./2026-27/668",
        "event": None,
        "exam": None,
        "notice_date": "2026-10-08",
        "raw_text": "VTU Circular VTU/BGM/Aca/Ph.D./2026-27/668 dated 8 October 2026 concerns the constitution and verification of the Research Advisory Committee for Research Scholars.",
    }
    urls = build_wp_search_urls(claim)
    assert urls[0] == "https://vtu.ac.in/?s=constitution+verification+research+advisory+committee"
    assert urls[1] == "https://vtu.ac.in/?s=668"


def test_navbar_pdfs_on_category_page_do_not_suppress_wp_post_discovery():
    def _handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if "/en/category/examination/" in u:
            return httpx.Response(200, text='<a href="https://vtu.ac.in/wp-content/uploads/2025/12/12B.pdf">12B</a>')
        if "/?s=" in u:
            return httpx.Response(
                200,
                text='<article><a href="https://vtu.ac.in/2026/10/41720/">CIRCULAR - Research Advisory Committee</a></article>',
            )
        if "/2026/10/41720/" in u:
            return httpx.Response(
                200,
                text='<a href="https://vtu.ac.in/wp-content/uploads/2026/10/Circular-10082026165551.pdf">Circular-10082026165551.pdf</a>',
            )
        return httpx.Response(200, text="<html></html>")

    c = httpx.Client(transport=httpx.MockTransport(_handler))
    cands = discover_official_candidates(
        {"circular_no": "", "event": "Research Advisory Committee", "raw_text": "Research Advisory Committee 2026"},
        category_urls=("https://vtu.ac.in/en/category/examination/",),
        client=c,
        sleep_fn=lambda _s: None,
        max_pages=1,
        cache_ttl=0,
    )
    assert len(cands) == 1
    assert cands[0]["pdf_url"] == "https://vtu.ac.in/wp-content/uploads/2026/10/Circular-10082026165551.pdf"
    assert cands[0]["source_url"] == "https://vtu.ac.in/2026/10/41720/"


def test_framing_verbs_stripped_from_natural_language_search_query():
    from core.official_source_checker import build_wp_search_urls

    claim = {
        "circular_no": "VTU/BGM/Aca/Ph.D./2026-27/668",
        "event": None,
        "exam": None,
        "notice_date": "2026-10-08",
        "raw_text": "VTU Circular VTU/BGM/Aca/Ph.D./2026-27/668 dated 8 October 2026 concerns the constitution and verification of the Research Advisory Committee for Research Scholars.",
    }
    urls = build_wp_search_urls(claim)
    assert urls[0] == "https://vtu.ac.in/?s=constitution+verification+research+advisory+committee"
    assert urls[1] == "https://vtu.ac.in/?s=668"


def test_subject_query_first_with_circular_no_fallback():
    from core.official_source_checker import build_wp_search_urls

    claim = {
        "circular_no": "VTU/BGM/Aca/Ph.D./2026-27/668",
        "event": None,
        "exam": None,
        "notice_date": "2026-10-08",
        "raw_text": "VTU/BGM/Aca/Ph.D./2026-27/668 dated 8 OCT 2026 Constitution and Verification of Research Advisory Committee for Research Scholars",
    }
    urls = build_wp_search_urls(claim)
    assert len(urls) == 2
    assert "research" in urls[0] and "advisory" in urls[0] and "committee" in urls[0]
    assert urls[1] == "https://vtu.ac.in/?s=668"

    def _handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if "research" in u and "advisory" in u:
            return httpx.Response(200, text='<article><a href="https://vtu.ac.in/2026/10/41720/">CIRCULAR - Constitution and verification of Research Advisory Committee</a></article>')
        if "/2026/10/41720/" in u:
            return httpx.Response(200, text='<a href="https://vtu.ac.in/wp-content/uploads/2026/10/Circular-10082026165551.pdf">Circular-10082026165551.pdf</a>')
        return httpx.Response(200, text="<html></html>")

    c = httpx.Client(transport=httpx.MockTransport(_handler))
    cands = discover_official_candidates(claim, category_urls=[], client=c, sleep_fn=lambda _s: None, cache_ttl=0)
    assert len(cands) == 1
    assert cands[0]["pdf_url"] == "https://vtu.ac.in/wp-content/uploads/2026/10/Circular-10082026165551.pdf"
    assert cands[0]["source_url"] == "https://vtu.ac.in/2026/10/41720/"


def test_framing_verbs_stripped_from_natural_language_search_query():
    from core.official_source_checker import build_wp_search_urls

    claim = {
        "circular_no": "VTU/BGM/Aca/Ph.D./2026-27/668",
        "event": None,
        "exam": None,
        "notice_date": "2026-10-08",
        "raw_text": "VTU Circular VTU/BGM/Aca/Ph.D./2026-27/668 dated 8 October 2026 concerns the constitution and verification of the Research Advisory Committee for Research Scholars.",
    }
    urls = build_wp_search_urls(claim)
    assert urls[0] == "https://vtu.ac.in/?s=constitution+verification+research+advisory+committee"
    assert urls[1] == "https://vtu.ac.in/?s=668"


def test_discover_official_candidates_checks_all_posts_without_early_stop():
    search_html = """
    <html><body>
      <article><h2><a href="https://vtu.ac.in/2026/08/41244/">Academic Calendar I Semester UG Programmes</a></h2></article>
      <article><h2><a href="https://vtu.ac.in/2026/12/42000/">Revised Academic Calendar I Semester UG Programmes</a></h2></article>
    </body></html>
    """
    aug_post_html = """
    <html><body>
      <a href="https://vtu.ac.in/wp-content/uploads/2026/08/aug-calendar.pdf">Academic Calendar I Semester UG Programmes</a>
    </body></html>
    """
    dec_post_html = """
    <html><body>
      <a href="https://vtu.ac.in/wp-content/uploads/2026/12/dec-revised-calendar.pdf">Revised Academic Calendar I Semester UG Programmes</a>
    </body></html>
    """
    visited = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        visited.append(url)
        if "?s=" in url:
            return httpx.Response(200, text=search_html)
        if url.rstrip("/") == "https://vtu.ac.in/2026/08/41244":
            return httpx.Response(200, text=aug_post_html)
        if url.rstrip("/") == "https://vtu.ac.in/2026/12/42000":
            return httpx.Response(200, text=dec_post_html)
        return httpx.Response(404, text="")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    claim = {
        "event": "revised",
        "exam": "I Semester UG programmes",
        "raw_text": "VTU Academic Calendar I Semester UG programmes",
    }
    try:
        cands = discover_official_candidates(
            claim,
            category_urls=[],
            client=client,
            sleep_fn=lambda _: None,
            max_post_pages=3,
        )
    finally:
        client.close()

    assert any("/2026/08/41244" in u for u in visited)
    assert any("/2026/12/42000" in u for u in visited)
    assert len(cands) == 2
    assert cands[0]["pdf_url"] == "https://vtu.ac.in/wp-content/uploads/2026/12/dec-revised-calendar.pdf"
    assert cands[0]["source_url"] == "https://vtu.ac.in/2026/12/42000/"


def test_match_candidates_prefers_december_over_august_and_revised_over_non_revised():
    claim = {"event": "academic calendar", "exam": "I Semester UG programmes"}
    cands = [
        {
            "title": "Academic Calendar I Semester UG Programmes",
            "date": None,
            "pdf_url": "https://vtu.ac.in/wp-content/uploads/2026/08/cal.pdf",
            "source_url": "https://vtu.ac.in/2026/08/41244/",
        },
        {
            "title": "Academic Calendar I Semester UG Programmes",
            "date": None,
            "pdf_url": "https://vtu.ac.in/wp-content/uploads/2026/12/cal.pdf",
            "source_url": "https://vtu.ac.in/2026/12/41999/",
        },
        {
            "title": "Revised Academic Calendar I Semester UG Programmes",
            "date": None,
            "pdf_url": "https://vtu.ac.in/wp-content/uploads/2026/12/cal-rev.pdf",
            "source_url": "https://vtu.ac.in/2026/12/42000/",
        },
    ]
    matched = match_candidates(claim, cands)
    assert [c["pdf_url"] for c in matched] == [
        "https://vtu.ac.in/wp-content/uploads/2026/12/cal-rev.pdf",
        "https://vtu.ac.in/wp-content/uploads/2026/12/cal.pdf",
        "https://vtu.ac.in/wp-content/uploads/2026/08/cal.pdf",
    ]


def test_match_candidates_uses_latest_date_across_pdf_url_and_source_url_and_preserves_provenance():
    claim = {"event": "academic calendar", "exam": "I Semester UG programmes"}
    cand_a = {
        "title": "Academic Calendar I Semester UG Programmes",
        "date": None,
        "pdf_url": "https://vtu.ac.in/wp-content/uploads/2026/08/old-upload.pdf",
        "source_url": "https://vtu.ac.in/2026/12/42000/",
    }
    cand_b = {
        "title": "Academic Calendar I Semester UG Programmes",
        "date": None,
        "pdf_url": "https://vtu.ac.in/wp-content/uploads/2026/09/mid-upload.pdf",
        "source_url": "https://vtu.ac.in/2026/08/41244/",
    }
    matched = match_candidates(claim, [cand_b, cand_a])
    assert len(matched) == 2
    assert matched[0]["source_url"] == "https://vtu.ac.in/2026/12/42000/"
    assert matched[0]["pdf_url"] == "https://vtu.ac.in/wp-content/uploads/2026/08/old-upload.pdf"
    assert matched[1]["source_url"] == "https://vtu.ac.in/2026/08/41244/"
    assert matched[1]["pdf_url"] == "https://vtu.ac.in/wp-content/uploads/2026/09/mid-upload.pdf"


def test_build_wp_search_urls_includes_raw_text_subject_queries():
    from core.official_source_checker import build_wp_search_urls

    claim = {
        "event": "revised",
        "exam": "I Semester of all UG programmes",
        "new_date": "2027-01-09",
        "circular_no": None,
        "raw_text": (
            "VTU has revised the last working day of the I Semester of all UG "
            "programmes for the academic year 2026-27 to 9 January 2027."
        ),
    }
    urls = build_wp_search_urls(claim)
    assert len(urls) == 4
    assert urls[0] == "https://vtu.ac.in/?s=revised+semester+all+programmes"
    assert "https://vtu.ac.in/?s=I+Semester+UG+academic+calendar+2026-27" in urls
    assert "https://vtu.ac.in/?s=last+working+day+I+Semester+UG" in urls
    assert "https://vtu.ac.in/?s=revised+academic+calendar+UG+2026-27" in urls


def test_discover_official_candidates_finds_december_revised_across_multiple_search_queries():
    clear_discovery_cache()
    q1_html = """
    <html><body>
      <article><h2><a href="https://vtu.ac.in/2026/08/41244/">Academic Calendar I Semester UG Programmes</a></h2></article>
    </body></html>
    """
    q2_html = """
    <html><body>
      <article><h2><a href="https://vtu.ac.in/2026/12/42000/">Revised Academic Calendar I Semester UG Programmes</a></h2></article>
    </body></html>
    """
    aug_post = '<html><body><a href="https://vtu.ac.in/wp-content/uploads/2026/08/aug.pdf">Academic Calendar I Semester UG Programmes</a></body></html>'
    dec_post = '<html><body><a href="https://vtu.ac.in/wp-content/uploads/2026/12/dec.pdf">Revised Academic Calendar I Semester UG Programmes</a></body></html>'

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "revised+semester+all+programmes" in url:
            return httpx.Response(200, text=q1_html)
        if "I+Semester+UG+academic+calendar" in url:
            return httpx.Response(200, text=q2_html)
        if "?s=" in url:
            return httpx.Response(200, text="<html><body></body></html>")
        if url.rstrip("/") == "https://vtu.ac.in/2026/08/41244":
            return httpx.Response(200, text=aug_post)
        if url.rstrip("/") == "https://vtu.ac.in/2026/12/42000":
            return httpx.Response(200, text=dec_post)
        return httpx.Response(404, text="")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    claim = {
        "event": "revised",
        "exam": "I Semester of all UG programmes",
        "raw_text": "VTU has revised the last working day of the I Semester of all UG programmes for the academic year 2026-27 to 9 January 2027.",
    }
    try:
        cands = discover_official_candidates(
            claim, category_urls=[], client=client, sleep_fn=lambda _: None
        )
    finally:
        client.close()

    assert len(cands) == 2
    assert cands[0]["pdf_url"] == "https://vtu.ac.in/wp-content/uploads/2026/12/dec.pdf"
    assert cands[0]["source_url"] == "https://vtu.ac.in/2026/12/42000/"


def test_match_candidates_ranks_i_sem_ug_above_other_sem_and_pg():
    claim = {
        "event": "revised",
        "exam": "I Semester of all UG programmes",
        "raw_text": "VTU revised academic calendar I Semester UG programmes 2026-27",
    }
    cands = [
        {
            "title": "Revised Academic Calendar for II semester of all PG programmes",
            "date": None,
            "pdf_url": "https://vtu.ac.in/wp-content/uploads/2026/12/pg-ii.pdf",
            "source_url": "https://vtu.ac.in/2026/12/50001/",
        },
        {
            "title": "Revised Academic Calendar for II, IV & VI Semester of all UG programmes",
            "date": None,
            "pdf_url": "https://vtu.ac.in/wp-content/uploads/2026/12/ug-even.pdf",
            "source_url": "https://vtu.ac.in/2026/12/50002/",
        },
        {
            "title": "Revised Academic Calendar for the I Semester of all UG Programmes",
            "date": None,
            "pdf_url": "https://vtu.ac.in/wp-content/uploads/2026/08/ug-i.pdf",
            "source_url": "https://vtu.ac.in/2026/08/41244/",
        },
    ]
    matched = match_candidates(claim, cands)
    assert [c["pdf_url"] for c in matched] == [
        "https://vtu.ac.in/wp-content/uploads/2026/08/ug-i.pdf",
        "https://vtu.ac.in/wp-content/uploads/2026/12/ug-even.pdf",
        "https://vtu.ac.in/wp-content/uploads/2026/12/pg-ii.pdf",
    ]


def test_discover_official_candidates_deduplicates_post_urls_across_queries():
    clear_discovery_cache()
    search_html = """
    <html><body>
      <article><h2><a href="https://vtu.ac.in/2026/12/42000/">Revised Academic Calendar I Semester UG Programmes</a></h2></article>
    </body></html>
    """
    post_html = '<html><body><a href="https://vtu.ac.in/wp-content/uploads/2026/12/dec.pdf">Revised Academic Calendar I Semester UG Programmes</a></body></html>'
    post_fetches = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal post_fetches
        url = str(request.url)
        if "?s=" in url:
            return httpx.Response(200, text=search_html)
        if url.rstrip("/") == "https://vtu.ac.in/2026/12/42000":
            post_fetches += 1
            return httpx.Response(200, text=post_html)
        return httpx.Response(404, text="")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    claim = {
        "event": "revised",
        "exam": "I Semester of all UG programmes",
        "raw_text": "VTU has revised the last working day of the I Semester of all UG programmes for the academic year 2026-27 to 9 January 2027.",
    }
    try:
        cands = discover_official_candidates(
            claim, category_urls=[], client=client, sleep_fn=lambda _: None
        )
    finally:
        client.close()

    assert post_fetches == 1
    assert len(cands) == 1


def test_discover_official_candidates_respects_discovery_budget():
    clear_discovery_cache()
    now = [0.0]
    requested = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        now[0] += 15.0  # Simulate 15s per request
        return httpx.Response(200, text='<a href="https://vtu.ac.in/en/category/examination/page/2/">Next</a>')

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        res = discover_official_candidates(
            {"circular_no": "VTU/2026/999"},
            category_urls=("https://vtu.ac.in/en/category/examination/",),
            client=client,
            sleep_fn=lambda _: None,
            clock_fn=lambda: now[0],
            discovery_budget_seconds=20.0,
        )
    finally:
        client.close()

    assert res == []
    # 1st WP search (15s) + 1st archive page (30s >= 20s) -> stops early
    assert len(requested) <= 2


def test_discover_circular_5260_from_official_post_page():
    clear_discovery_cache()
    search_html = """
    <html><body>
      <article><h2><a href="https://vtu.ac.in/2026/12/42275/">Revision of Subject Code - Mathematical Concepts for Aerospace Engineering (MAS)</a></h2></article>
    </body></html>
    """
    post_html = """
    <html><body>
      <a href="https://vtu.ac.in/wp-content/uploads/2026/12/5260-Revision-Subject-Code-–MAS-I-Sem-MTech-5.pdf">5260-Revision-Subject-Code-–MAS-I-Sem-MTech-5.pdf</a>
    </body></html>
    """

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "?s=" in url:
            return httpx.Response(200, text=search_html)
        if url.rstrip("/") == "https://vtu.ac.in/2026/12/42275":
            return httpx.Response(200, text=post_html)
        return httpx.Response(404, text="")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    claim = {
        "circular_no": "5260",
        "notice_date": "2026-12-14",
        "raw_text": "Mathematical Concepts for Aerospace Engineering (MAS) First Semester M.Tech circular No. 5260",
    }
    try:
        cands = discover_official_candidates(
            claim, category_urls=[], client=client, sleep_fn=lambda _: None
        )
    finally:
        client.close()

    assert len(cands) == 1
    assert cands[0]["source_url"] == "https://vtu.ac.in/2026/12/42275/"
    assert "5260-Revision-Subject-Code" in cands[0]["pdf_url"]
