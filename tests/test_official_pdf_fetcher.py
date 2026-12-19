"""Tests for Stage 3: core/official_pdf_fetcher.py (mocked HTTP only)."""

import httpx

from core.official_pdf_fetcher import MAX_PDF_BYTES, download_and_parse_official_pdf


def _mock_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_successful_download_and_parse(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "core.official_pdf_fetcher.parse_pdf",
        lambda path: [{"file": path.name, "page": 1, "text": "Official VTU Circular 870", "mode": "text"}],
    )
    client = _mock_client(
        lambda req: httpx.Response(200, headers={"Content-Type": "application/pdf"}, content=b"%PDF-1.4\nbody")
    )
    hits = download_and_parse_official_pdf(
        "https://vtu.ac.in/wp-content/uploads/2026/08/870.pdf",
        circular_no="VTU/Exam/QPDS/CW(1)/2026-2027/870",
        date="2026-08-22",
        cache_dir=tmp_path,
        client=client,
    )
    assert len(hits) == 1
    assert set(hits[0].keys()) >= {"text", "circular_no", "date", "file", "page", "score", "source_url"}
    assert hits[0]["source_url"] == "https://vtu.ac.in/wp-content/uploads/2026/08/870.pdf"
    assert hits[0]["page"] == 1


def test_exact_25mb_accepted_and_over_25mb_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "core.official_pdf_fetcher.parse_pdf",
        lambda path: [{"file": path.name, "page": 1, "text": "Valid 25MB", "mode": "text"}],
    )
    exact_payload = b"%PDF-" + b"0" * (MAX_PDF_BYTES - 5)
    c_ok = _mock_client(lambda req: httpx.Response(200, content=exact_payload))
    hits_ok = download_and_parse_official_pdf("https://vtu.ac.in/ok.pdf", cache_dir=tmp_path, client=c_ok)
    assert len(hits_ok) == 1

    over_payload = b"%PDF-" + b"0" * (MAX_PDF_BYTES - 4)
    c_big = _mock_client(lambda req: httpx.Response(200, headers={"Content-Length": "100"}, content=over_payload))
    hits_big = download_and_parse_official_pdf("https://vtu.ac.in/big.pdf", cache_dir=tmp_path, client=c_big)
    assert hits_big == []
    assert not (tmp_path / "big.pdf").exists()


def test_rejects_html_invalid_magic_redirects_and_external_domains(tmp_path):
    c_html = _mock_client(lambda req: httpx.Response(200, headers={"Content-Type": "text/html"}, content=b"<html></html>"))
    assert download_and_parse_official_pdf("https://vtu.ac.in/a.pdf", cache_dir=tmp_path, client=c_html) == []

    c_magic = _mock_client(lambda req: httpx.Response(200, headers={"Content-Type": "application/pdf"}, content=b"NOTPDF"))
    assert download_and_parse_official_pdf("https://vtu.ac.in/b.pdf", cache_dir=tmp_path, client=c_magic) == []
    assert not (tmp_path / "b.pdf").exists()

    c_redir = _mock_client(lambda req: httpx.Response(302, headers={"Location": "https://vtu.ac.in/other.pdf"}))
    assert download_and_parse_official_pdf("https://vtu.ac.in/c.pdf", cache_dir=tmp_path, client=c_redir) == []

    assert download_and_parse_official_pdf("https://vtu.ac.in.example.com/d.pdf", cache_dir=tmp_path) == []


def test_network_and_parser_failures_handled_safely(tmp_path, monkeypatch):
    def err_handler(req):
        raise httpx.ReadTimeout("timeout", request=req)

    assert download_and_parse_official_pdf(
        "https://vtu.ac.in/t.pdf", cache_dir=tmp_path, client=_mock_client(err_handler)
    ) == []

    monkeypatch.setattr("core.official_pdf_fetcher.parse_pdf", lambda path: (_ for _ in ()).throw(RuntimeError("encrypted")))
    c_ok = _mock_client(lambda req: httpx.Response(200, content=b"%PDF-1.4\n"))
    assert download_and_parse_official_pdf("https://vtu.ac.in/enc.pdf", cache_dir=tmp_path, client=c_ok) == []


_PDF_BYTES = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF\n"


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_permanent_storage_default_dir_and_manifest(tmp_path, monkeypatch):
    import json
    import core.official_pdf_fetcher as fetcher

    perm_dir = tmp_path / "data" / "official_circulars"
    monkeypatch.setattr(fetcher, "DEFAULT_OFFICIAL_CIRCULARS_DIR", perm_dir)
    monkeypatch.setattr(fetcher, "parse_pdf", lambda p: [{"file": p.name, "page": 1, "text": "Saved text"}])

    c = _client(lambda r: httpx.Response(200, content=_PDF_BYTES, headers={"content-type": "application/octet-stream"}))
    hits = fetcher.download_and_parse_official_pdf("https://vtu.ac.in/wp-content/uploads/2026/01/4837.pdf", client=c)
    assert len(hits) == 1
    assert (perm_dir / "4837.pdf").is_file()
    manifest = json.loads((perm_dir / ".manifest.json").read_text(encoding="utf-8"))
    assert manifest == {"https://vtu.ac.in/wp-content/uploads/2026/01/4837.pdf": "4837.pdf"}


def test_reuse_existing_valid_pdf_without_http(tmp_path, monkeypatch):
    import core.official_pdf_fetcher as fetcher

    monkeypatch.setattr(fetcher, "parse_pdf", lambda p: [{"file": p.name, "page": 1, "text": "Cached text"}])
    c_ok = _client(lambda r: httpx.Response(200, content=_PDF_BYTES, headers={"content-type": "application/pdf"}))
    url = "https://vtu.ac.in/wp-content/uploads/2026/01/cached.pdf"
    assert len(fetcher.download_and_parse_official_pdf(url, cache_dir=tmp_path, client=c_ok)) == 1

    def _fail_http(_req):
        raise AssertionError("HTTP should not be called when valid PDF is cached")

    c_fail = _client(_fail_http)
    hits = fetcher.download_and_parse_official_pdf(url, cache_dir=tmp_path, client=c_fail)
    assert len(hits) == 1
    assert hits[0]["text"] == "Cached text"
    assert hits[0]["source_url"] == url


def test_different_urls_same_basename_no_overwrite(tmp_path, monkeypatch):
    import json
    import core.official_pdf_fetcher as fetcher

    monkeypatch.setattr(fetcher, "parse_pdf", lambda p: [{"file": p.name, "page": 1, "text": "Notice"}])
    c = _client(lambda r: httpx.Response(200, content=_PDF_BYTES, headers={"content-type": "application/pdf"}))
    url1 = "https://vtu.ac.in/2025/notice.pdf"
    url2 = "https://vtu.ac.in/2026/notice.pdf"

    fetcher.download_and_parse_official_pdf(url1, cache_dir=tmp_path, client=c)
    fetcher.download_and_parse_official_pdf(url2, cache_dir=tmp_path, client=c)

    manifest = json.loads((tmp_path / ".manifest.json").read_text(encoding="utf-8"))
    assert manifest[url1] == "notice.pdf"
    assert manifest[url2] != "notice.pdf"
    assert manifest[url2].startswith("notice__") and manifest[url2].endswith(".pdf")
    assert (tmp_path / manifest[url1]).is_file()
    assert (tmp_path / manifest[url2]).is_file()


def test_invalid_cached_pdf_redownloaded(tmp_path, monkeypatch):
    import json
    import core.official_pdf_fetcher as fetcher

    url = "https://vtu.ac.in/2026/corrupt.pdf"
    (tmp_path / "corrupt.pdf").write_bytes(b"NOT_A_PDF")
    (tmp_path / ".manifest.json").write_text(json.dumps({url: "corrupt.pdf"}), encoding="utf-8")

    monkeypatch.setattr(fetcher, "parse_pdf", lambda p: [{"file": p.name, "page": 1, "text": "Fresh"}])
    c = _client(lambda r: httpx.Response(200, content=_PDF_BYTES, headers={"content-type": "application/pdf"}))
    hits = fetcher.download_and_parse_official_pdf(url, cache_dir=tmp_path, client=c)
    assert len(hits) == 1
    assert (tmp_path / "corrupt.pdf").read_bytes() == _PDF_BYTES


def test_parse_failure_cleans_up_temp_and_skips_manifest(tmp_path, monkeypatch):
    import core.official_pdf_fetcher as fetcher

    monkeypatch.setattr(fetcher, "parse_pdf", lambda p: (_ for _ in ()).throw(RuntimeError("bad pdf")))
    c = _client(lambda r: httpx.Response(200, content=_PDF_BYTES, headers={"content-type": "application/pdf"}))
    assert fetcher.download_and_parse_official_pdf("https://vtu.ac.in/bad.pdf", cache_dir=tmp_path, client=c) == []
    assert list(tmp_path.iterdir()) == []


def test_external_url_rejected_before_cache_access(tmp_path, monkeypatch):
    import json
    import core.official_pdf_fetcher as fetcher

    evil_url = "https://evil.example.com/4837.pdf"
    (tmp_path / "4837.pdf").write_bytes(_PDF_BYTES)
    (tmp_path / ".manifest.json").write_text(json.dumps({evil_url: "4837.pdf"}), encoding="utf-8")
    monkeypatch.setattr(fetcher, "parse_pdf", lambda p: [{"file": p.name, "page": 1, "text": "Should not read"}])
    assert fetcher.download_and_parse_official_pdf(evil_url, cache_dir=tmp_path) == []


def test_duplicate_in_corpus_reused_without_saving_copy_and_reused_on_second_call(tmp_path, monkeypatch):
    import hashlib
    import json
    import core.official_pdf_fetcher as fetcher

    corpus_dir = tmp_path / "corpus"
    official_dir = tmp_path / "official"
    corpus_dir.mkdir()
    (corpus_dir / "4837.pdf").write_bytes(_PDF_BYTES)
    expected_hash = hashlib.sha256(_PDF_BYTES).hexdigest()

    monkeypatch.setattr(fetcher, "parse_pdf", lambda p: [{"file": p.name, "page": 1, "text": "Corpus 4837"}])
    c = _client(lambda r: httpx.Response(200, content=_PDF_BYTES, headers={"content-type": "application/pdf"}))
    url = "https://vtu.ac.in/wp-content/uploads/2023/12/4837.pdf"

    hits1 = fetcher.download_and_parse_official_pdf(url, cache_dir=official_dir, corpus_dir=corpus_dir, client=c)
    assert len(hits1) == 1
    assert hits1[0]["file"] == "4837.pdf"
    assert not (official_dir / "4837.pdf").exists()

    manifest = json.loads((official_dir / ".manifest.json").read_text(encoding="utf-8"))
    assert manifest[url] == {"source": "corpus", "file": "4837.pdf", "sha256": expected_hash}

    c_fail = _client(lambda _r: (_ for _ in ()).throw(AssertionError("HTTP should not be called")))
    hits2 = fetcher.download_and_parse_official_pdf(url, cache_dir=official_dir, corpus_dir=corpus_dir, client=c_fail)
    assert len(hits2) == 1
    assert hits2[0]["file"] == "4837.pdf"


def test_corpus_manifest_rejects_missing_hash_mismatch_and_traversal(tmp_path):
    import core.official_pdf_fetcher as fetcher

    corpus_dir = tmp_path / "corpus"
    official_dir = tmp_path / "official"
    corpus_dir.mkdir()
    official_dir.mkdir()
    (corpus_dir / "ok.pdf").write_bytes(_PDF_BYTES)

    assert fetcher._resolve_manifest_entry({"source": "corpus", "file": "missing.pdf", "sha256": "abc"}, official_dir, corpus_dir) is None
    assert fetcher._resolve_manifest_entry({"source": "corpus", "file": "ok.pdf", "sha256": "wronghash"}, official_dir, corpus_dir) is None
    assert fetcher._resolve_manifest_entry({"source": "corpus", "file": "../ok.pdf", "sha256": "abc"}, official_dir, corpus_dir) is None
    assert fetcher._resolve_manifest_entry("../ok.pdf", official_dir, corpus_dir) is None
