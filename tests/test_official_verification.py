"""Tests for Stage 4: core/official_verification.py (fully mocked)."""

from core.official_verification import verify_with_official_fallback

FIVE_KEYS = {"result", "circular_no", "file", "page", "clause"}


def test_existing_verdict_skips_official_fallback():
    called = {"discover": False}
    local_res = {
        "result": "supports",
        "circular_no": "VTU/2026/870",
        "file": "2026-08_timetable_02.pdf",
        "page": 4,
        "clause": "Draft Time Table",
    }
    res, prov = verify_with_official_fallback(
        {"circular_no": "VTU/2026/870"},
        [{"file": "2026-08_timetable_02.pdf", "page": 4, "text": "Draft Time Table"}],
        discover_fn=lambda c: (called.__setitem__("discover", True), [])[1],
        verify_fn=lambda c, h: local_res,
    )
    assert res == local_res
    assert set(res.keys()) == FIVE_KEYS
    assert called["discover"] is False
    assert prov["used_official_fallback"] is False


def test_not_found_triggers_fallback_and_preserves_provenance():
    cands = [
        {
            "title": "Circular 900",
            "date": "2026-12-01",
            "pdf_url": "https://vtu.ac.in/wp-content/uploads/2026/12/900.pdf",
            "source_url": "https://vtu.ac.in/en/category/examination/",
        },
        {
            "title": "Circular 900 duplicate",
            "date": "2026-12-01",
            "pdf_url": "https://vtu.ac.in/wp-content/uploads/2026/12/900.pdf",
            "source_url": "https://vtu.ac.in/en/category/examination/",
        },
    ]
    fetch_calls = []

    def fake_fetch(url, **kw):
        fetch_calls.append(url)
        return [{"file": "900.pdf", "page": 2, "text": "Official 900", "circular_no": "VTU/2026/900", "date": "2026-12-01", "score": 1.0}]

    def fake_verify(claim, hits):
        if hits and hits[0]["file"] == "900.pdf":
            return {"result": "supports", "circular_no": "VTU/2026/900", "file": "900.pdf", "page": 2, "clause": "Official 900"}
        return {"result": "not_found", "circular_no": None, "file": None, "page": None, "clause": None}

    res, prov = verify_with_official_fallback(
        {"circular_no": "VTU/2026/900"},
        [],
        discover_fn=lambda c: cands,
        fetch_fn=fake_fetch,
        verify_fn=fake_verify,
    )
    assert res["result"] == "supports"
    assert set(res.keys()) == FIVE_KEYS
    assert fetch_calls == ["https://vtu.ac.in/wp-content/uploads/2026/12/900.pdf"]
    assert prov["used_official_fallback"] is True
    assert prov["official_pdf_url"] == "https://vtu.ac.in/wp-content/uploads/2026/12/900.pdf"
    assert prov["official_page"] == 2


def test_official_not_found_and_download_failure_stay_not_found():
    nf = {"result": "not_found", "circular_no": None, "file": None, "page": None, "clause": None}
    res, prov = verify_with_official_fallback(
        {"circular_no": "VTU/2026/999"},
        [],
        discover_fn=lambda c: [{"pdf_url": "https://vtu.ac.in/999.pdf", "source_url": "https://vtu.ac.in/en/category/examination/"}],
        fetch_fn=lambda url, **kw: [],
        verify_fn=lambda c, h: nf,
    )
    assert res["result"] == "not_found"
    assert set(res.keys()) == FIVE_KEYS
    assert prov["official_pdf_url"] is None


def test_real_p3_verifier_integration():
    """Verify official evidence using the real core.verifier.verify function (no network)."""
    claim = {
        "event": "postponement",
        "exam": None,
        "new_date": "2026-12-15",
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
    }
    official_hits = [
        {
            "file": "2026-08_timetable_02.pdf",
            "page": 4,
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "date": "2026-08-22",
            "score": 1.0,
            "text": (
                "Visvesvaraya Technological University, Belagavi Revised DraftTime Table "
                "forEligible Students of B.E./B.Tech., Summer / Makeup Examinations,June/July 2026 "
                "16-09-2026,Wednesday BBOK407 12-10-2026, Monday B**405* Registrar (Evaluation)"
            ),
            "source_url": "https://vtu.ac.in/wp-content/uploads/2026/08/2026-08_timetable_02.pdf",
        }
    ]
    res, prov = verify_with_official_fallback(
        claim,
        [],
        discover_fn=lambda c: [
            {
                "pdf_url": "https://vtu.ac.in/wp-content/uploads/2026/08/2026-08_timetable_02.pdf",
                "source_url": "https://vtu.ac.in/en/category/examination/",
                "date": "2026-08-22",
            }
        ],
        fetch_fn=lambda url, **kw: official_hits,
    )
    assert res["result"] == "contradicts"
    assert set(res.keys()) == FIVE_KEYS
    assert res["file"] == "2026-08_timetable_02.pdf"
    assert res["page"] == 4
    assert prov["used_official_fallback"] is True
    assert prov["official_pdf_url"] == "https://vtu.ac.in/wp-content/uploads/2026/08/2026-08_timetable_02.pdf"
    assert prov["official_page"] == 4


def test_multiple_candidate_fallback_and_dedup():
    """Candidate 1 returns not_found; candidate 2 succeeds; duplicate URLs are not fetched twice."""
    cands = [
        {"pdf_url": "https://vtu.ac.in/c1.pdf", "source_url": "https://vtu.ac.in/en/category/examination/"},
        {"pdf_url": "https://vtu.ac.in/c1.pdf", "source_url": "https://vtu.ac.in/en/category/examination/"},
        {"pdf_url": "https://vtu.ac.in/c2.pdf", "source_url": "https://vtu.ac.in/en/category/administration/"},
    ]
    fetched = []

    def fake_fetch(url, **kw):
        fetched.append(url)
        return [{"file": url.rsplit("/", 1)[-1], "page": 3, "text": "Official text"}]

    def fake_verify(claim, hits):
        if hits and hits[0]["file"] == "c2.pdf":
            return {"result": "supports", "circular_no": "VTU/2026/901", "file": "c2.pdf", "page": 3, "clause": "Official text"}
        return {"result": "not_found", "circular_no": None, "file": None, "page": None, "clause": None}

    res, prov = verify_with_official_fallback(
        {"circular_no": "VTU/2026/901"},
        [],
        discover_fn=lambda c: cands,
        fetch_fn=fake_fetch,
        verify_fn=fake_verify,
    )
    assert fetched == ["https://vtu.ac.in/c1.pdf", "https://vtu.ac.in/c2.pdf"]
    assert res["result"] == "supports"
    assert set(res.keys()) == FIVE_KEYS
    assert prov["official_pdf_url"] == "https://vtu.ac.in/c2.pdf"
    assert prov["official_source_url"] == "https://vtu.ac.in/en/category/administration/"
    assert prov["official_page"] == 3


def test_discovery_exception_returns_safe_not_found():
    def _boom(_claim):
        raise RuntimeError("Unexpected discovery failure")

    result, prov = verify_with_official_fallback(
        {"circular_no": "VTU/TEST/1"},
        [],
        discover_fn=_boom,
        verify_fn=lambda _c, _h: {
            "result": "not_found",
            "circular_no": None,
            "file": None,
            "page": None,
            "clause": None,
        },
    )
    assert set(result.keys()) == {"result", "circular_no", "file", "page", "clause"}
    assert result["result"] == "not_found"
    assert prov == {
        "used_official_fallback": False,
        "official_source_url": None,
        "official_pdf_url": None,
        "official_page": None,
    }


def _not_found():
    return {
        "result": "not_found",
        "circular_no": None,
        "file": None,
        "page": None,
        "clause": None,
    }


def test_tier1_supports_skips_tier2_and_tier3(tmp_path, monkeypatch):
    import json
    import core.official_verification as ov

    (tmp_path / "a.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    (tmp_path / ".manifest.json").write_text(json.dumps({"https://vtu.ac.in/a.pdf": "a.pdf"}), encoding="utf-8")
    monkeypatch.setattr(ov, "parse_pdf", lambda _p: (_ for _ in ()).throw(AssertionError("Tier 2 should not run")))

    res, prov = ov.verify_with_official_fallback(
        {"circular_no": "VTU/1"},
        [{"text": "hit"}],
        discover_fn=lambda _c: (_ for _ in ()).throw(AssertionError("Tier 3 should not run")),
        verify_fn=lambda _c, _h: {"result": "supports", "circular_no": "VTU/1", "file": "c.pdf", "page": 1, "clause": "ok"},
        official_dir=tmp_path,
    )
    assert res["result"] == "supports"
    assert prov["used_official_fallback"] is False


def test_tier1_contradicts_skips_tier2_and_tier3(tmp_path, monkeypatch):
    import json
    import core.official_verification as ov

    (tmp_path / "a.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    (tmp_path / ".manifest.json").write_text(json.dumps({"https://vtu.ac.in/a.pdf": "a.pdf"}), encoding="utf-8")
    monkeypatch.setattr(ov, "parse_pdf", lambda _p: (_ for _ in ()).throw(AssertionError("Tier 2 should not run")))

    res, prov = ov.verify_with_official_fallback(
        {"circular_no": "VTU/1"},
        [{"text": "hit"}],
        discover_fn=lambda _c: (_ for _ in ()).throw(AssertionError("Tier 3 should not run")),
        verify_fn=lambda _c, _h: {"result": "contradicts", "circular_no": "VTU/1", "file": "c.pdf", "page": 1, "clause": "no"},
        official_dir=tmp_path,
    )
    assert res["result"] == "contradicts"
    assert prov["used_official_fallback"] is False


def test_tier2_supports_skips_tier3(tmp_path, monkeypatch):
    import json
    import core.official_verification as ov

    url = "https://vtu.ac.in/wp-content/uploads/2023/12/4837.pdf"
    (tmp_path / "4837.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    (tmp_path / ".manifest.json").write_text(json.dumps({url: "4837.pdf"}), encoding="utf-8")
    monkeypatch.setattr(ov, "parse_pdf", lambda p: [{"file": p.name, "page": 2, "text": "Official cached text"}])

    def _verify(_c, hits):
        if not hits:
            return _not_found()
        return {"result": "supports", "circular_no": "VTU/4837", "file": "4837.pdf", "page": 2, "clause": "Official cached text"}

    res, prov = ov.verify_with_official_fallback(
        {"circular_no": "VTU/4837"},
        [],
        discover_fn=lambda _c: (_ for _ in ()).throw(AssertionError("Tier 3 should not run")),
        verify_fn=_verify,
        official_dir=tmp_path,
    )
    assert set(res.keys()) == {"result", "circular_no", "file", "page", "clause"}
    assert res["result"] == "supports"
    assert prov == {
        "used_official_fallback": True,
        "official_source_url": None,
        "official_pdf_url": url,
        "official_page": 2,
    }


def test_tier2_contradicts_skips_tier3(tmp_path, monkeypatch):
    import json
    import core.official_verification as ov

    url = "https://vtu.ac.in/wp-content/uploads/2023/12/4837.pdf"
    (tmp_path / "4837.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    (tmp_path / ".manifest.json").write_text(json.dumps({url: "4837.pdf"}), encoding="utf-8")
    monkeypatch.setattr(ov, "parse_pdf", lambda p: [{"file": p.name, "page": 1, "text": "12 DEC 2023"}])

    def _verify(_c, hits):
        if not hits:
            return _not_found()
        return {"result": "contradicts", "circular_no": "VTU/4837", "file": "4837.pdf", "page": 1, "clause": "12 DEC 2023"}

    res, prov = ov.verify_with_official_fallback(
        {"circular_no": "VTU/4837"},
        [],
        discover_fn=lambda _c: (_ for _ in ()).throw(AssertionError("Tier 3 should not run")),
        verify_fn=_verify,
        official_dir=tmp_path,
    )
    assert res["result"] == "contradicts"
    assert prov["used_official_fallback"] is True
    assert prov["official_pdf_url"] == url


def test_tier2_not_found_calls_tier3(tmp_path, monkeypatch):
    import json
    import core.official_verification as ov

    (tmp_path / "a.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    (tmp_path / ".manifest.json").write_text(json.dumps({"https://vtu.ac.in/a.pdf": "a.pdf"}), encoding="utf-8")
    monkeypatch.setattr(ov, "parse_pdf", lambda p: [{"file": p.name, "page": 1, "text": "unrelated"}])

    called = []
    res, _ = ov.verify_with_official_fallback(
        {"circular_no": "VTU/999"},
        [],
        discover_fn=lambda _c: called.append(True) or [],
        verify_fn=lambda _c, _h: _not_found(),
        official_dir=tmp_path,
    )
    assert called == [True]
    assert res["result"] == "not_found"


def test_tier2_empty_folder_and_malformed_manifest_call_tier3(tmp_path):
    import core.official_verification as ov

    called = []
    ov.verify_with_official_fallback(
        {"circular_no": "VTU/1"},
        [],
        discover_fn=lambda _c: called.append("empty") or [],
        verify_fn=lambda _c, _h: _not_found(),
        official_dir=tmp_path,
    )
    (tmp_path / ".manifest.json").write_text("{bad json", encoding="utf-8")
    ov.verify_with_official_fallback(
        {"circular_no": "VTU/1"},
        [],
        discover_fn=lambda _c: called.append("malformed") or [],
        verify_fn=lambda _c, _h: _not_found(),
        official_dir=tmp_path,
    )
    assert called == ["empty", "malformed"]


def test_tier2_skips_invalid_pdf_and_unapproved_url_and_handles_multiple(tmp_path, monkeypatch):
    import json
    import core.official_verification as ov

    (tmp_path / "bad.pdf").write_bytes(b"NOT_PDF")
    (tmp_path / "good.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    (tmp_path / ".manifest.json").write_text(
        json.dumps({
            "https://evil.example.com/evil.pdf": "good.pdf",
            "https://vtu.ac.in/missing.pdf": "missing.pdf",
            "https://vtu.ac.in/bad.pdf": "bad.pdf",
            "https://vtu.ac.in/good.pdf": "good.pdf",
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(ov, "parse_pdf", lambda p: [{"file": p.name, "page": 3, "text": "Matched"}])

    def _verify(_c, hits):
        if hits and hits[0]["source_url"] == "https://vtu.ac.in/good.pdf":
            return {"result": "supports", "circular_no": "VTU/GOOD", "file": "good.pdf", "page": 3, "clause": "Matched"}
        return _not_found()

    res, prov = ov.verify_with_official_fallback(
        {"circular_no": "VTU/GOOD"},
        [],
        discover_fn=lambda _c: (_ for _ in ()).throw(AssertionError("Tier 3 should not run")),
        verify_fn=_verify,
        official_dir=tmp_path,
    )
    assert res["result"] == "supports"
    assert prov["official_pdf_url"] == "https://vtu.ac.in/good.pdf"
    assert prov["official_page"] == 3


def test_tier2_unexpected_result_skipped_and_falls_back_to_tier3(tmp_path, monkeypatch):
    import json
    import core.official_verification as ov

    (tmp_path / "a.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    (tmp_path / ".manifest.json").write_text(json.dumps({"https://vtu.ac.in/a.pdf": "a.pdf"}), encoding="utf-8")
    monkeypatch.setattr(ov, "parse_pdf", lambda p: [{"file": p.name, "page": 1, "text": "text"}])

    tier3_called = []

    def _verify(_c, hits):
        if hits:
            return {"result": "error", "circular_no": None, "file": "a.pdf", "page": 1, "clause": None}
        return _not_found()

    res, _ = ov.verify_with_official_fallback(
        {"circular_no": "VTU/1"},
        [],
        discover_fn=lambda _c: tier3_called.append(True) or [],
        verify_fn=_verify,
        official_dir=tmp_path,
    )
    assert tier3_called == [True]
    assert res["result"] == "not_found"


def test_tier2_does_not_false_contradict_unrelated_cached_pdf(tmp_path, monkeypatch):
    import json
    import core.official_verification as ov
    from core.verifier import verify

    (tmp_path / "4837.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    (tmp_path / "409.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    (tmp_path / ".manifest.json").write_text(
        json.dumps({
            "https://vtu.ac.in/wp-content/uploads/2023/12/4837.pdf": "4837.pdf",
            "https://vtu.ac.in/wp-content/uploads/2026/10/409.pdf": "409.pdf",
        }),
        encoding="utf-8",
    )

    def _fake_parse(p):
        if p.name == "4837.pdf":
            return [{"file": "4837.pdf", "page": 1, "text": "REF: VTU/BGM/Aca/SA/Cirs/2023-24/4837 DATE: 12 DEC 2023 Ombudsperson"}]
        return [{"file": "409.pdf", "page": 1, "text": "DATE: 17 OCT 2026 VTU/BGM/Minor/1062/2026-27/3608 Revised-Notification Minor Degree"}]

    monkeypatch.setattr(ov, "parse_pdf", _fake_parse)
    monkeypatch.setattr(
        "core.verifier.chat_json",
        lambda **_kw: {"result": "supports", "clause": "DATE: 17 OCT 2026 VTU/BGM/Minor/1062/2026-27/3608 Revised-Notification Minor Degree"},
    )
    claim = {
        "event": None,
        "exam": None,
        "new_date": None,
        "circular_no": "VTU/BGM/Minor/1062/2026-27/3608",
        "issuer": "VTU",
        "notice_date": "2026-10-17",
        "is_negated": False,
        "raw_text": "VTU/BGM/Minor/1062/2026-27/3608 dated 17 OCT 2026 Minor Degree",
    }
    res, prov = ov.verify_with_official_fallback(
        claim,
        [],
        discover_fn=lambda _c: (_ for _ in ()).throw(AssertionError("Tier 3 should not run")),
        verify_fn=verify,
        official_dir=tmp_path,
    )
    assert res["result"] == "supports"
    assert res["file"] == "409.pdf"
    assert prov["official_pdf_url"] == "https://vtu.ac.in/wp-content/uploads/2026/10/409.pdf"
    assert prov["official_page"] == 1


def test_tier2_verifies_corpus_referenced_manifest_entry(tmp_path, monkeypatch):
    import hashlib
    import json
    import core.official_verification as ov

    corpus_dir = tmp_path / "corpus"
    official_dir = tmp_path / "official"
    corpus_dir.mkdir()
    official_dir.mkdir()
    pdf_bytes = b"%PDF-1.4\n%%EOF\n"
    (corpus_dir / "4837.pdf").write_bytes(pdf_bytes)
    h = hashlib.sha256(pdf_bytes).hexdigest()

    url = "https://vtu.ac.in/wp-content/uploads/2023/12/4837.pdf"
    (official_dir / ".manifest.json").write_text(
        json.dumps({
            "https://vtu.ac.in/bad.pdf": {"source": "corpus", "file": "../bad.pdf", "sha256": "00"},
            url: {"source": "corpus", "file": "4837.pdf", "sha256": h},
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(ov, "DEFAULT_CORPUS_DIR", corpus_dir)
    monkeypatch.setattr(ov, "parse_pdf", lambda p: [{"file": p.name, "page": 1, "text": "Ombudsperson 4837"}])

    res, prov = ov.verify_with_official_fallback(
        {"circular_no": "4837"},
        [],
        discover_fn=lambda _c: (_ for _ in ()).throw(AssertionError("Tier 3 should not run")),
        verify_fn=lambda _c, hits: (
            _not_found() if not hits
            else {"result": "supports", "circular_no": "4837", "file": hits[0]["file"], "page": 1, "clause": "Ombudsperson 4837"}
        ),
        official_dir=official_dir,
    )
    assert res["result"] == "supports"
    assert res["file"] == "4837.pdf"
    assert prov["official_pdf_url"] == url


def test_tier3_does_not_inherit_claim_metadata_and_avoids_false_contradiction(tmp_path):
    import core.official_verification as ov
    from core.verifier import verify

    seen_calls = []

    def _fetch(pdf_url, circular_no=None, date=None, source_url=None):
        seen_calls.append((pdf_url, circular_no, date))
        if pdf_url.endswith("unrelated.pdf"):
            return [{
                "text": "VTU Exam Manual 2024. General instructions for his/ her application.",
                "circular_no": circular_no,
                "date": date,
                "file": "unrelated.pdf",
                "page": 50,
                "score": 1.0,
                "source_url": pdf_url,
            }]
        return [{
            "text": "VISVESVARAYA TECHNOLOGICAL UNIVERSITY\nREF: VTU/FICTIONAL/9999/2099-00/0000\nDATE: 01 JAN 2099\nQuantum Teleportation Exam Postponement",
            "circular_no": circular_no,
            "date": date,
            "file": "match.pdf",
            "page": 1,
            "score": 1.0,
            "source_url": pdf_url,
        }]

    claim = {
        "event": "Quantum Teleportation Exam Postponement",
        "exam": "B.E. 9th Sem",
        "new_date": "2099-01-01",
        "circular_no": "VTU/FICTIONAL/9999/2099-00/0000",
        "issuer": "VTU",
        "notice_date": "2099-01-01",
        "is_negated": False,
        "raw_text": "VTU/FICTIONAL/9999/2099-00/0000 dated 2099-01-01 Quantum Teleportation Exam Postponement",
    }

    # Unrelated candidate alone must return not_found, never contradicts
    res_nf, _ = ov.verify_with_official_fallback(
        claim,
        [],
        discover_fn=lambda _c: [{"pdf_url": "https://vtu.ac.in/unrelated.pdf", "source_url": "https://vtu.ac.in/?s=0000", "date": None}],
        fetch_fn=_fetch,
        verify_fn=verify,
        official_dir=tmp_path,
    )
    assert res_nf["result"] == "not_found"
    assert seen_calls == [("https://vtu.ac.in/unrelated.pdf", None, None)]

    # Candidate's own date is passed, and Tier 3 continues to next candidate
    seen_calls.clear()
    res_ok, prov_ok = ov.verify_with_official_fallback(
        claim,
        [],
        discover_fn=lambda _c: [
            {"pdf_url": "https://vtu.ac.in/unrelated.pdf", "source_url": "https://vtu.ac.in/?s=0000", "date": "2024-10-01"},
            {"pdf_url": "https://vtu.ac.in/match.pdf", "source_url": "https://vtu.ac.in/?s=match", "date": "2099-01-01"},
        ],
        fetch_fn=_fetch,
        verify_fn=lambda _c, hits: (
            _not_found() if not hits or hits[0]["file"] == "unrelated.pdf"
            else {"result": "supports", "circular_no": "VTU/FICTIONAL/9999/2099-00/0000", "file": "match.pdf", "page": 1, "clause": "Quantum Teleportation Exam Postponement"}
        ),
        official_dir=tmp_path,
    )
    assert seen_calls == [
        ("https://vtu.ac.in/unrelated.pdf", None, "2024-10-01"),
        ("https://vtu.ac.in/match.pdf", None, "2099-01-01"),
    ]
    assert set(res_ok.keys()) == {"result", "circular_no", "file", "page", "clause"}
    assert res_ok["result"] == "supports"
    assert prov_ok["official_pdf_url"] == "https://vtu.ac.in/match.pdf"


def test_rac_668_ocr_date_supports_without_tier3(tmp_path, monkeypatch):
    import json
    import core.official_verification as ov
    from core.claim_extractor import extract_claim
    from core.verifier import verify

    url = "https://vtu.ac.in/wp-content/uploads/2026/10/Circular-10082026165551.pdf"
    post_url = "https://vtu.ac.in/2026/10/41720/"
    (tmp_path / "Circular-10082026165551.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
    (tmp_path / ".manifest.json").write_text(
        json.dumps({url: {"file": "Circular-10082026165551.pdf", "source_url": post_url}}),
        encoding="utf-8",
    )

    ocr_text = (
        "Visvesvaraya Technological University\n"
        "VTU/BGM/Aca/Ph.D./2026-27/668\n"
        "Date:  8 0CT 2026\n"
        "CIRCULAR\n"
        "Sub: Constitution and Verification of Research Advisory Committee for Research Scholars reg...\n"
    )
    monkeypatch.setattr(ov, "_parse_pdf_cached", lambda _p: [{"file": "Circular-10082026165551.pdf", "page": 1, "text": ocr_text}])

    raw = "VTU Circular VTU/BGM/Aca/Ph.D./2026-27/668 dated 8 October 2026 concerns the constitution and verification of the Research Advisory Committee for Research Scholars."
    claim = extract_claim(raw)
    claim["raw_text"] = raw

    res, prov = ov.verify_with_official_fallback(
        claim,
        [],
        discover_fn=lambda _c: (_ for _ in ()).throw(AssertionError("Tier 3 should not run")),
        verify_fn=verify,
        official_dir=tmp_path,
    )
    assert res["result"] == "supports"
    assert res["circular_no"] == "VTU/BGM/Aca/Ph.D./2026-27/668"
    assert res["file"] == "Circular-10082026165551.pdf"
    assert res["page"] == 1
    assert prov["used_official_fallback"] is True
    assert prov["official_source_url"] == post_url
    assert prov["official_pdf_url"] == url
    assert prov["official_page"] == 1


def test_tier2_verified_pdf_not_reverified_in_tier3(tmp_path, monkeypatch):
    import json
    from core.official_verification import verify_with_official_fallback

    pdf_path = tmp_path / "cached.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%fake")
    url = "https://vtu.ac.in/wp-content/uploads/2026/12/cached.pdf"
    (tmp_path / ".manifest.json").write_text(
        json.dumps({url: {"filename": "cached.pdf", "pdf_url": url, "source_url": "https://vtu.ac.in/2026/12/1/"}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "core.official_verification._load_manifest",
        lambda d: {url: {"filename": "cached.pdf", "pdf_url": url, "source_url": "https://vtu.ac.in/2026/12/1/"}},
    )
    monkeypatch.setattr(
        "core.official_verification._resolve_manifest_entry",
        lambda *a, **kw: pdf_path,
    )
    monkeypatch.setattr(
        "core.official_verification._parse_pdf_cached",
        lambda p: [{"page": 1, "text": "Cached official text"}],
    )
    monkeypatch.setattr(
        "core.official_verification._build_hits",
        lambda *a, **kw: [{"file": "cached.pdf", "page": 1, "text": "Cached official text"}],
    )

    fetch_calls = []
    res, prov = verify_with_official_fallback(
        {"circular_no": "VTU/2026/1"},
        [],
        discover_fn=lambda c: [{"pdf_url": url, "source_url": "https://vtu.ac.in/2026/12/1/"}],
        fetch_fn=lambda u, **kw: (fetch_calls.append(u), [])[1],
        verify_fn=lambda c, h: {"result": "not_found", "circular_no": None, "file": None, "page": None, "clause": None},
        official_dir=tmp_path,
    )
    assert res["result"] == "not_found"
    assert fetch_calls == []


def test_tier2_unexpected_result_allows_tier3_retry(tmp_path, monkeypatch):
    import json
    from core.official_verification import verify_with_official_fallback

    pdf_path = tmp_path / "cached.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%fake")
    url = "https://vtu.ac.in/wp-content/uploads/2026/12/cached.pdf"
    (tmp_path / ".manifest.json").write_text(
        json.dumps({url: {"filename": "cached.pdf", "pdf_url": url, "source_url": "https://vtu.ac.in/2026/12/1/"}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "core.official_verification._load_manifest",
        lambda d: {url: {"filename": "cached.pdf", "pdf_url": url, "source_url": "https://vtu.ac.in/2026/12/1/"}},
    )
    monkeypatch.setattr(
        "core.official_verification._resolve_manifest_entry",
        lambda *a, **kw: pdf_path,
    )
    monkeypatch.setattr(
        "core.official_verification._parse_pdf_cached",
        lambda p: [{"page": 1, "text": "Cached official text"}],
    )
    monkeypatch.setattr(
        "core.official_verification._build_hits",
        lambda *a, **kw: [{"file": "cached.pdf", "page": 1, "text": "Cached official text"}],
    )

    calls = {"n": 0}
    def fake_verify(c, h):
        calls["n"] += 1
        if calls["n"] == 2:  # Tier 2
            return {"result": "error", "circular_no": None, "file": None, "page": None, "clause": None}
        if calls["n"] == 3:  # Tier 3 retry
            return {"result": "supports", "circular_no": "VTU/2026/1", "file": "cached.pdf", "page": 1, "clause": "OK"}
        return {"result": "not_found", "circular_no": None, "file": None, "page": None, "clause": None}

    res, prov = verify_with_official_fallback(
        {"circular_no": "VTU/2026/1"},
        [],
        discover_fn=lambda c: [{"pdf_url": url, "source_url": "https://vtu.ac.in/2026/12/1/"}],
        fetch_fn=lambda u, **kw: [{"file": "cached.pdf", "page": 1, "text": "OK"}],
        verify_fn=fake_verify,
        official_dir=tmp_path,
    )
    assert res["result"] == "supports"
    assert prov["used_official_fallback"] is True


def test_tier2_missing_pdf_not_skipped_in_tier3(tmp_path):
    import json
    from core.official_verification import verify_with_official_fallback

    url = "https://vtu.ac.in/wp-content/uploads/2026/12/missing.pdf"
    (tmp_path / ".manifest.json").write_text(
        json.dumps({url: {"filename": "missing.pdf", "pdf_url": url}}),
        encoding="utf-8",
    )
    fetch_calls = []
    res, _ = verify_with_official_fallback(
        {"circular_no": "VTU/2026/2"},
        [],
        discover_fn=lambda c: [{"pdf_url": url}],
        fetch_fn=lambda u, **kw: (fetch_calls.append(u), [])[1],
        verify_fn=lambda c, h: {"result": "not_found", "circular_no": None, "file": None, "page": None, "clause": None},
        official_dir=tmp_path,
    )
    assert res["result"] == "not_found"
    assert fetch_calls == [url]


def test_tier2_parse_failure_not_skipped_in_tier3(tmp_path, monkeypatch):
    import json
    from core.official_verification import verify_with_official_fallback

    pdf_path = tmp_path / "bad.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%bad")
    url = "https://vtu.ac.in/wp-content/uploads/2026/12/bad.pdf"
    (tmp_path / ".manifest.json").write_text(
        json.dumps({url: {"filename": "bad.pdf", "pdf_url": url}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "core.official_verification._parse_pdf_cached",
        lambda p: (_ for _ in ()).throw(RuntimeError("corrupt")),
    )
    fetch_calls = []
    verify_with_official_fallback(
        {"circular_no": "VTU/2026/3"},
        [],
        discover_fn=lambda c: [{"pdf_url": url}],
        fetch_fn=lambda u, **kw: (fetch_calls.append(u), [])[1],
        verify_fn=lambda c, h: {"result": "not_found", "circular_no": None, "file": None, "page": None, "clause": None},
        official_dir=tmp_path,
    )
    assert fetch_calls == [url]


def test_tier2_verify_exception_not_skipped_in_tier3(tmp_path, monkeypatch):
    import json
    from core.official_verification import verify_with_official_fallback

    pdf_path = tmp_path / "exc.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%ok")
    url = "https://vtu.ac.in/wp-content/uploads/2026/12/exc.pdf"
    (tmp_path / ".manifest.json").write_text(
        json.dumps({url: {"filename": "exc.pdf", "pdf_url": url}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "core.official_verification._load_manifest",
        lambda d: {url: {"filename": "exc.pdf", "pdf_url": url}},
    )
    monkeypatch.setattr(
        "core.official_verification._resolve_manifest_entry",
        lambda *a, **kw: pdf_path,
    )
    monkeypatch.setattr(
        "core.official_verification._parse_pdf_cached",
        lambda p: [{"page": 1, "text": "Text"}],
    )
    monkeypatch.setattr(
        "core.official_verification._build_hits",
        lambda *a, **kw: [{"file": "exc.pdf", "page": 1, "text": "Text"}],
    )
    calls = {"n": 0}
    fetch_calls = []

    def fake_verify(c, h):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("ollama timeout")
        return {"result": "not_found", "circular_no": None, "file": None, "page": None, "clause": None}

    verify_with_official_fallback(
        {"circular_no": "VTU/2026/4"},
        [],
        discover_fn=lambda c: [{"pdf_url": url}],
        fetch_fn=lambda u, **kw: (fetch_calls.append(u), [{"file": "exc.pdf", "page": 1, "text": "Text"}])[1],
        verify_fn=fake_verify,
        official_dir=tmp_path,
    )
    assert fetch_calls == [url]


def test_equivalent_urls_deduplicated_and_distinct_queries_preserved(tmp_path):
    from core.official_verification import verify_with_official_fallback

    cands = [
        {"pdf_url": "HTTPS://VTU.AC.IN/wp-content/uploads/2026/12/a.pdf?id=1"},
        {"pdf_url": "https://vtu.ac.in/wp-content/uploads/2026/12/a.pdf?id=1#page=2"},
        {"pdf_url": "https://vtu.ac.in/wp-content/uploads/2026/12/a.pdf?id=2"},
    ]
    fetch_calls = []
    verify_with_official_fallback(
        {"circular_no": "VTU/2026/5"},
        [],
        discover_fn=lambda c: cands,
        fetch_fn=lambda u, **kw: (fetch_calls.append(u), [])[1],
        verify_fn=lambda c, h: {"result": "not_found", "circular_no": None, "file": None, "page": None, "clause": None},
        official_dir=tmp_path,
    )
    assert fetch_calls == [
        "HTTPS://VTU.AC.IN/wp-content/uploads/2026/12/a.pdf?id=1",
        "https://vtu.ac.in/wp-content/uploads/2026/12/a.pdf?id=2",
    ]


def test_tier3_three_candidate_limit_enforced(tmp_path):
    from core.official_verification import verify_with_official_fallback

    cands = [
        {"pdf_url": f"https://vtu.ac.in/wp-content/uploads/2026/12/{i}.pdf"}
        for i in range(5)
    ]
    fetch_calls = []
    verify_with_official_fallback(
        {"circular_no": "VTU/2026/6"},
        [],
        discover_fn=lambda c: cands,
        fetch_fn=lambda u, **kw: (fetch_calls.append(u), [])[1],
        verify_fn=lambda c, h: {"result": "not_found", "circular_no": None, "file": None, "page": None, "clause": None},
        official_dir=tmp_path,
    )
    assert len(fetch_calls) == 3


def test_tier3_not_found_candidate_persisted_to_permanent_cache(tmp_path, monkeypatch):
    from core import official_verification

    seen_cache_dirs = []

    def fake_dl(pdf_url, circular_no=None, date=None, cache_dir=None, source_url=None, **kw):
        seen_cache_dirs.append(cache_dir)
        return [{"file": "irrelevant.pdf", "page": 1, "text": "Irrelevant"}]

    monkeypatch.setattr(official_verification, "download_and_parse_official_pdf", fake_dl)
    res, prov = official_verification.verify_with_official_fallback(
        {"circular_no": "VTU/2026/99"},
        [],
        discover_fn=lambda c: [{"pdf_url": "https://vtu.ac.in/wp-content/uploads/2026/12/irrelevant.pdf"}],
        fetch_fn=fake_dl,
        verify_fn=lambda c, h: {"result": "not_found", "circular_no": None, "file": None, "page": None, "clause": None},
        official_dir=tmp_path,
    )
    assert res["result"] == "not_found"
    assert seen_cache_dirs == [tmp_path]


def test_tier3_verified_candidate_persisted_to_permanent_cache(tmp_path, monkeypatch):
    from core import official_verification

    seen_cache_dirs = []

    def fake_dl(pdf_url, circular_no=None, date=None, cache_dir=None, source_url=None, **kw):
        seen_cache_dirs.append(cache_dir)
        return [{"file": "verified.pdf", "page": 1, "text": "Verified"}]

    monkeypatch.setattr(official_verification, "download_and_parse_official_pdf", fake_dl)

    def fake_verify(c, h):
        if h and h[0].get("file") == "verified.pdf":
            return {"result": "supports", "circular_no": "VTU/2026/100", "file": "verified.pdf", "page": 1, "clause": "Verified"}
        return {"result": "not_found", "circular_no": None, "file": None, "page": None, "clause": None}

    res, prov = official_verification.verify_with_official_fallback(
        {"circular_no": "VTU/2026/100"},
        [],
        discover_fn=lambda c: [{"pdf_url": "https://vtu.ac.in/wp-content/uploads/2026/12/verified.pdf", "source_url": "https://vtu.ac.in/2026/12/100/"}],
        fetch_fn=fake_dl,
        verify_fn=fake_verify,
        official_dir=tmp_path,
    )
    assert res["result"] == "supports"
    assert prov["used_official_fallback"] is True
    assert seen_cache_dirs == [tmp_path]


def test_parse_pdf_cached_rejects_mismatched_sha256_and_falls_back(tmp_path, monkeypatch):
    import json
    from core import official_verification

    corpus_dir = tmp_path / "data" / "circulars"
    corpus_dir.mkdir(parents=True)
    parsed_dir = tmp_path / "store" / "parsed"
    parsed_dir.mkdir(parents=True)

    pdf_path = corpus_dir / "sample.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\nactual content")
    (parsed_dir / "sample.json").write_text(
        json.dumps({"pdf_sha256": "0" * 64, "pages": [{"page": 1, "text": "Stale"}]}),
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(official_verification, "DEFAULT_CORPUS_DIR", corpus_dir)
    official_verification._PARSED_PDF_CACHE.clear()
    parse_calls = []
    monkeypatch.setattr(
        official_verification,
        "parse_pdf",
        lambda p: (parse_calls.append(p), [{"page": 1, "text": "Fresh"}])[1],
    )

    pages = official_verification._parse_pdf_cached(pdf_path)
    assert parse_calls == [pdf_path]
    assert pages == [{"page": 1, "text": "Fresh"}]


def test_parse_pdf_cached_rejects_corrupt_json_and_falls_back(tmp_path, monkeypatch):
    from core import official_verification

    corpus_dir = tmp_path / "data" / "circulars"
    corpus_dir.mkdir(parents=True)
    parsed_dir = tmp_path / "store" / "parsed"
    parsed_dir.mkdir(parents=True)

    pdf_path = corpus_dir / "corrupt.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\ncontent")
    (parsed_dir / "corrupt.json").write_text("{not valid json", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(official_verification, "DEFAULT_CORPUS_DIR", corpus_dir)
    official_verification._PARSED_PDF_CACHE.clear()
    parse_calls = []
    monkeypatch.setattr(
        official_verification,
        "parse_pdf",
        lambda p: (parse_calls.append(p), [{"page": 1, "text": "Parsed"}])[1],
    )

    pages = official_verification._parse_pdf_cached(pdf_path)
    assert parse_calls == [pdf_path]
    assert pages == [{"page": 1, "text": "Parsed"}]


def test_parse_pdf_cached_reuses_valid_hash_backed_cache(tmp_path, monkeypatch):
    import hashlib
    import json
    from core import official_verification

    corpus_dir = tmp_path / "data" / "circulars"
    corpus_dir.mkdir(parents=True)
    parsed_dir = tmp_path / "store" / "parsed"
    parsed_dir.mkdir(parents=True)

    pdf_path = corpus_dir / "valid.pdf"
    pdf_bytes = b"%PDF-1.4\nvalid content"
    pdf_path.write_bytes(pdf_bytes)
    sha = hashlib.sha256(pdf_bytes).hexdigest()
    (parsed_dir / "valid.json").write_text(
        json.dumps({"pdf_sha256": sha, "pages": [{"page": 1, "text": "Cached"}]}),
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(official_verification, "DEFAULT_CORPUS_DIR", corpus_dir)
    official_verification._PARSED_PDF_CACHE.clear()
    parse_calls = []
    monkeypatch.setattr(official_verification, "parse_pdf", lambda p: (parse_calls.append(p), [])[1])

    pages = official_verification._parse_pdf_cached(pdf_path)
    assert parse_calls == []
    assert pages == [{"page": 1, "text": "Cached"}]


def test_parse_pdf_cached_migrates_legacy_list_and_reuses_on_second_call(tmp_path, monkeypatch):
    import hashlib
    import json
    from core import official_verification

    corpus_dir = tmp_path / "data" / "circulars"
    corpus_dir.mkdir(parents=True)
    parsed_dir = tmp_path / "store" / "parsed"
    parsed_dir.mkdir(parents=True)

    pdf_path = corpus_dir / "legacy.pdf"
    pdf_bytes = b"%PDF-1.4\nlegacy content"
    pdf_path.write_bytes(pdf_bytes)
    expected_sha = hashlib.sha256(pdf_bytes).hexdigest()
    (parsed_dir / "legacy.json").write_text(
        json.dumps([{"page": 1, "text": "Legacy"}]),
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(official_verification, "DEFAULT_CORPUS_DIR", corpus_dir)
    official_verification._PARSED_PDF_CACHE.clear()
    parse_calls = []
    monkeypatch.setattr(
        official_verification,
        "parse_pdf",
        lambda p: (parse_calls.append(p), [{"page": 1, "text": "Migrated"}])[1],
    )

    pages1 = official_verification._parse_pdf_cached(pdf_path)
    assert parse_calls == [pdf_path]
    assert pages1 == [{"page": 1, "text": "Migrated"}]

    migrated = json.loads((parsed_dir / "legacy.json").read_text(encoding="utf-8"))
    assert migrated["pdf_sha256"] == expected_sha
    assert migrated["pages"] == [{"page": 1, "text": "Migrated"}]

    official_verification._PARSED_PDF_CACHE.clear()
    pages2 = official_verification._parse_pdf_cached(pdf_path)
    assert parse_calls == [pdf_path]  # Not reparsed on second call
    assert pages2 == [{"page": 1, "text": "Migrated"}]


def test_parse_pdf_cached_reparses_when_pdf_modified_or_hash_missing(tmp_path, monkeypatch):
    import hashlib
    import json
    from core import official_verification

    corpus_dir = tmp_path / "data" / "circulars"
    corpus_dir.mkdir(parents=True)
    parsed_dir = tmp_path / "store" / "parsed"
    parsed_dir.mkdir(parents=True)

    pdf_path = corpus_dir / "mod.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\nv1")
    # Missing hash
    (parsed_dir / "mod.json").write_text(
        json.dumps({"pages": [{"page": 1, "text": "NoHash"}]}),
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(official_verification, "DEFAULT_CORPUS_DIR", corpus_dir)
    official_verification._PARSED_PDF_CACHE.clear()
    parse_calls = []
    monkeypatch.setattr(
        official_verification,
        "parse_pdf",
        lambda p: (parse_calls.append(p), [{"page": 1, "text": f"v{len(parse_calls)}"}])[1],
    )

    assert official_verification._parse_pdf_cached(pdf_path) == [{"page": 1, "text": "v1"}]
    assert len(parse_calls) == 1

    # Modify PDF -> must reparse
    pdf_path.write_bytes(b"%PDF-1.4\nv2-updated")
    official_verification._PARSED_PDF_CACHE.clear()
    assert official_verification._parse_pdf_cached(pdf_path) == [{"page": 1, "text": "v2"}]
    assert len(parse_calls) == 2
    saved = json.loads((parsed_dir / "mod.json").read_text(encoding="utf-8"))
    assert saved["pdf_sha256"] == hashlib.sha256(b"%PDF-1.4\nv2-updated").hexdigest()


def test_tier2_deduplicates_identical_sha256_pdfs(tmp_path, monkeypatch):
    import json
    from core import official_verification as ov

    pdf_a = tmp_path / "dup_a.pdf"
    pdf_b = tmp_path / "dup_b.pdf"
    pdf_c = tmp_path / "unique_c.pdf"
    pdf_a.write_bytes(b"%PDF-1.4 identical")
    pdf_b.write_bytes(b"%PDF-1.4 identical")
    pdf_c.write_bytes(b"%PDF-1.4 different")

    manifest = {
        "https://vtu.ac.in/wp-content/uploads/2026/12/dup_a.pdf": {"file": "dup_a.pdf"},
        "https://vtu.ac.in/wp-content/uploads/2026/12/dup_b.pdf": {"file": "dup_b.pdf"},
        "https://vtu.ac.in/wp-content/uploads/2026/12/unique_c.pdf": {"file": "unique_c.pdf"},
    }
    (tmp_path / ".manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    monkeypatch.setattr(
        ov,
        "_parse_pdf_cached",
        lambda p: [{"page": 1, "text": "same text" if "dup_" in p.name else "different text"}],
    )
    calls = []

    def _fake_verify(claim, hits):
        calls.append([h["file"] for h in hits])
        return {"result": "not_found", "circular_no": None, "file": None, "page": None, "clause": None}

    ov._verify_tier2_cached_official_pdfs(
        {"raw_text": "test", "circular_no": "5260"},
        _fake_verify,
        tmp_path,
    )
    assert len(calls) == 2
    assert calls[0] == ["dup_a.pdf"]
    assert calls[1] == ["unique_c.pdf"]
