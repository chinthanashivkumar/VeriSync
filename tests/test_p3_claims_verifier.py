"""Unit tests for P3 modules: core/llm.py, core/claim_extractor.py, core/verifier.py."""
from types import SimpleNamespace

import httpx
import ollama
import pytest

import config
from core import claim_extractor, llm, pipeline, verifier
from core.llm import LLMConnectionError, LLMResponseError


class _DummyClient:
    """Fake ollama.Client for testing core/llm.py without a running server."""

    def __init__(self, response=None, exc=None):
        self.response = response
        self.exc = exc
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc is not None:
            raise self.exc
        return self.response


# ---------------------------------------------------------------------------
# core/llm.py tests
# ---------------------------------------------------------------------------


def test_llm_chat_json_uses_qwen_temp_zero_and_parses_json(monkeypatch):
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("OLLAMA_TIMEOUT_SECONDS", raising=False)

    fake_resp = SimpleNamespace(
        message=SimpleNamespace(content='{"event": "postponement", "issuer": "VTU"}')
    )
    dummy = _DummyClient(response=fake_resp)
    created_hosts = []

    def fake_client(host=None, timeout=None):
        created_hosts.append((host, timeout))
        return dummy

    monkeypatch.setattr(ollama, "Client", fake_client)

    out = llm.chat_json("Extract claim", system_prompt="Be strict.")
    assert out == {"event": "postponement", "issuer": "VTU"}
    assert config.DEFAULT_OLLAMA_TIMEOUT_SECONDS == 180.0
    assert created_hosts == [(llm.OLLAMA_BASE_URL, 180.0)]
    assert len(dummy.calls) == 1
    call = dummy.calls[0]
    assert call["model"] == llm.OLLAMA_MODEL
    assert call["format"] == "json"
    assert call["options"] == {"temperature": 0}
    assert call["messages"][0]["role"] == "system"
    assert call["messages"][1]["role"] == "user"


def test_llm_uses_env_timeout_and_passes_to_ollama_client(monkeypatch):
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "45")
    fake_resp = SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))
    dummy = _DummyClient(response=fake_resp)
    created_hosts = []

    def fake_client(host=None, timeout=None):
        created_hosts.append((host, timeout))
        return dummy

    monkeypatch.setattr(ollama, "Client", fake_client)

    assert config.get_ollama_timeout_seconds() == 45.0
    assert llm.chat_json("Ping") == {"ok": True}
    assert created_hosts == [(llm.OLLAMA_BASE_URL, 45.0)]


@pytest.mark.parametrize("bad_timeout", ["0", "-10", "not-a-number"])
def test_invalid_env_timeout_raises_value_error(monkeypatch, bad_timeout):
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", bad_timeout)
    with pytest.raises(ValueError, match="OLLAMA_TIMEOUT_SECONDS"):
        config.get_ollama_timeout_seconds()


def test_llm_raises_actionable_connection_error_on_timeout(monkeypatch):
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "30")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b-instruct")
    err = httpx.ReadTimeout("timed out")
    dummy = _DummyClient(exc=err)
    monkeypatch.setattr(ollama, "Client", lambda host=None, timeout=None: dummy)

    with pytest.raises(LLMConnectionError) as exc_info:
        llm.chat_json("Verify")

    msg = str(exc_info.value)
    assert "30s" in msg
    assert "OLLAMA_TIMEOUT_SECONDS" in msg
    assert "qwen2.5:3b-instruct" in msg


def test_extract_and_verify_both_use_configured_3b_model_and_timeout(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b-instruct")
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "90")

    responses = iter(
        [
            SimpleNamespace(
                message=SimpleNamespace(
                    content=(
                        '{"event": "postponement", "exam": "5th sem", '
                        '"new_date": "2026-12-20", '
                        '"circular_no": "VTU/EXAM/2026/125", '
                        '"issuer": "VTU", "notice_date": "2026-12-06"}'
                    )
                )
            ),
            SimpleNamespace(
                message=SimpleNamespace(
                    content=(
                        '{"result": "supports", "hit_index": 0, '
                        '"clause": "5th sem exams postponed to 2026-12-20"}'
                    )
                )
            ),
        ]
    )
    client_calls = []

    class _SeqClient:
        def chat(self, **kwargs):
            client_calls.append(kwargs)
            return next(responses)

    created_hosts = []

    def fake_client(host=None, timeout=None):
        created_hosts.append((host, timeout))
        return _SeqClient()

    monkeypatch.setattr(ollama, "Client", fake_client)

    notice = (
        "VTU Circular No. VTU/EXAM/2026/125 dated 2026-12-06: "
        "5th sem exams postponed to 2026-12-20."
    )
    claim = claim_extractor.extract_claim(notice)
    hits = [
        {
            "text": "VTU/EXAM/2026/125: 5th sem exams postponed to 2026-12-20",
            "circular_no": "VTU/EXAM/2026/125",
            "date": "2026-12-06",
            "file": "c125.pdf",
            "page": 1,
            "score": 9.0,
        }
    ]
    ver_res = verifier.verify(claim, hits)

    assert ver_res["result"] == "supports"
    assert created_hosts == [
        (llm.OLLAMA_BASE_URL, 90.0),
        (llm.OLLAMA_BASE_URL, 90.0),
    ]
    assert [c["model"] for c in client_calls] == [
        "qwen2.5:3b-instruct",
        "qwen2.5:3b-instruct",
    ]


def test_llm_chat_json_strips_markdown_fences(monkeypatch):
    fake_resp = {"message": {"content": "```json\n{\"result\": \"supports\"}\n```"}}
    dummy = _DummyClient(response=fake_resp)
    monkeypatch.setattr(ollama, "Client", lambda host=None, timeout=None: dummy)

    assert llm.chat_json("Verify") == {"result": "supports"}


def test_llm_chat_json_raises_response_error_on_invalid_json(monkeypatch):
    fake_resp = SimpleNamespace(message=SimpleNamespace(content="not valid json at all"))
    dummy = _DummyClient(response=fake_resp)
    monkeypatch.setattr(ollama, "Client", lambda host=None, timeout=None: dummy)

    with pytest.raises(LLMResponseError):
        llm.chat_json("Extract")


def test_llm_chat_json_raises_response_error_on_non_object_json(monkeypatch):
    fake_resp = SimpleNamespace(message=SimpleNamespace(content='["a", "b"]'))
    dummy = _DummyClient(response=fake_resp)
    monkeypatch.setattr(ollama, "Client", lambda host=None, timeout=None: dummy)

    with pytest.raises(LLMResponseError):
        llm.chat_json("Extract")


def test_llm_chat_json_raises_connection_error_when_ollama_unreachable(monkeypatch):
    err = httpx.ConnectError("Connection refused")
    dummy = _DummyClient(exc=err)
    monkeypatch.setattr(ollama, "Client", lambda host=None, timeout=None: dummy)

    with pytest.raises(LLMConnectionError):
        llm.chat_json("Extract")


def test_llm_chat_json_raises_response_error_on_ollama_response_error(monkeypatch):
    err = ollama.ResponseError("model not found", status_code=404)
    dummy = _DummyClient(exc=err)
    monkeypatch.setattr(ollama, "Client", lambda host=None, timeout=None: dummy)

    with pytest.raises(LLMResponseError):
        llm.chat_json("Extract")


# ---------------------------------------------------------------------------
# core/claim_extractor.py tests
# ---------------------------------------------------------------------------


def test_extract_claim_real_matching_message_and_notice_date(monkeypatch):
    message = (
        "VTU Circular Ref. No. VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 "
        "dated 10.08.2026: 3rd sem examination postponed to 12th Dec 2026."
    )

    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "event": "postponement",
            "exam": "3rd sem",
            "new_date": "12 Dec 2026",
            "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
            "issuer": "VTU",
            "notice_date": "10.08.2026",
            "extra_field": "should be dropped",
        },
    )

    claim = claim_extractor.extract_claim(message)
    assert set(claim.keys()) == {
        "event",
        "exam",
        "new_date",
        "circular_no",
        "issuer",
        "notice_date",
    }
    assert claim == {
        "event": "postponement",
        "exam": "3rd sem",
        "new_date": "2026-12-12",
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "issuer": "VTU",
        "notice_date": "2026-08-10",
    }


def test_extract_claim_missing_fields_and_invalid_notice_date(monkeypatch):
    message = "3rd sem exams postponed. No circular number or date given."

    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "event": "postponement",
            "exam": "3rd sem",
            "new_date": "N/A",
            "circular_no": "",
            "issuer": "unknown",
            "notice_date": "not a date",
        },
    )

    claim = claim_extractor.extract_claim(message)
    assert claim == {
        "event": "postponement",
        "exam": "3rd sem",
        "new_date": None,
        "circular_no": None,
        "issuer": None,
        "notice_date": None,
    }


def test_extract_claim_prevents_invented_circular_no(monkeypatch):
    message = "VTU 5th sem exams are postponed to 2026-12-20."

    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "event": "postponement",
            "exam": "5th sem",
            "new_date": "2026-12-20",
            "circular_no": "VTU/BGM/Reg(E)/PS/2026-2027/999",
            "issuer": "VTU",
            "notice_date": None,
        },
    )

    claim = claim_extractor.extract_claim(message)
    assert claim["circular_no"] is None


def test_extract_claim_rejects_invented_notice_date_and_invalid_new_date(monkeypatch):
    message = "VTU Notification: 3rd sem exams postponed to next Monday."

    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "event": "postponement",
            "exam": "3rd sem",
            "new_date": "next Monday",
            "circular_no": None,
            "issuer": "VTU",
            "notice_date": "2026-12-06",
        },
    )

    claim = claim_extractor.extract_claim(message)
    assert claim["new_date"] is None
    assert claim["notice_date"] is None


def test_extract_claim_rejects_mismatched_notice_date_and_accepts_month_name(monkeypatch):
    message = "VTU Circular dated 4th November, 2026: exams postponed to 2026-02-30."

    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "event": "postponement",
            "exam": None,
            "new_date": "2026-02-30",
            "circular_no": None,
            "issuer": "VTU",
            "notice_date": "2026-11-05",
        },
    )
    claim_mismatch = claim_extractor.extract_claim(message)
    assert claim_mismatch["new_date"] is None
    assert claim_mismatch["notice_date"] is None

    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "event": "postponement",
            "exam": None,
            "new_date": None,
            "circular_no": None,
            "issuer": "VTU",
            "notice_date": "2026-11-04",
        },
    )
    claim_match = claim_extractor.extract_claim(message)
    assert claim_match["notice_date"] == "2026-11-04"


def test_extract_claim_empty_message_skips_llm(monkeypatch):
    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        return {}

    monkeypatch.setattr(claim_extractor, "chat_json", fail_if_called)

    claim = claim_extractor.extract_claim("   ")
    assert called is False
    assert claim == {
        "event": None,
        "exam": None,
        "new_date": None,
        "circular_no": None,
        "issuer": None,
        "notice_date": None,
    }


# ---------------------------------------------------------------------------
# core/verifier.py tests
# ---------------------------------------------------------------------------


def test_verify_real_matching_message_supports(monkeypatch):
    claim = {
        "event": "application for various documents",
        "exam": None,
        "new_date": None,
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "issuer": "VTU",
        "notice_date": "2026-08-10",
    }
    hits = [
        {
            "text": "Circular VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 dated 10.08.2026 regarding application for various documents issued from Examination Section.",
            "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
            "date": "2026-08-10",
            "file": "circular_781.pdf",
            "page": 1,
            "score": 8.4,
        }
    ]

    captured = {}

    def fake_chat_json(prompt, system_prompt=None):
        captured["prompt"] = prompt
        return {
            "result": "supports",
            "hit_index": 0,
            "clause": "Circular VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 dated 10.08.2026 regarding application for various documents",
        }

    monkeypatch.setattr(verifier, "chat_json", fake_chat_json)

    res = verifier.verify(claim, hits)
    assert res == {
        "result": "supports",
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "file": "circular_781.pdf",
        "page": 1,
        "clause": "Circular VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 dated 10.08.2026 regarding application for various documents",
    }
    assert "circular_781.pdf" in captured["prompt"]


def test_verify_altered_date_contradicts(monkeypatch):
    claim = {
        "event": "postponement",
        "exam": "3rd sem",
        "new_date": "2026-12-25",
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "issuer": "VTU",
        "notice_date": "2026-08-22",
    }
    hits = [
        {
            "text": "Notification VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026: 3rd sem examinations are postponed to 15.12.2026.",
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "date": "2026-08-22",
            "file": "qpds_870.pdf",
            "page": 2,
            "score": 7.2,
        }
    ]

    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "result": "contradicts",
            "hit_index": 0,
            "clause": "3rd sem examinations are postponed to 15.12.2026.",
        },
    )

    res = verifier.verify(claim, hits)
    assert res["result"] == "contradicts"
    assert res["circular_no"] == "VTU/Exam/QPDS/CW(1)/2026-2027/870"
    assert res["file"] == "qpds_870.pdf"
    assert res["page"] == 2
    assert res["clause"] == "3rd sem examinations are postponed to 15.12.2026."


def test_verify_altered_circular_number_contradicts(monkeypatch):
    claim = {
        "event": "submission of online application forms",
        "exam": "BE/BTech",
        "new_date": None,
        "circular_no": "VTU/BGM/Reg(E)/PS/letters/2026-2027/9999",
        "issuer": "VTU",
        "notice_date": "2026-11-04",
    }
    hits = [
        {
            "text": "Official letter VTU/BGM/Reg(E)/PS/letters/2026-2027/1283 dated 04.11.2026 for submission of online application forms.",
            "circular_no": "VTU/BGM/Reg(E)/PS/letters/2026-2027/1283",
            "date": "2026-11-04",
            "file": "letter_1283.pdf",
            "page": 1,
            "score": 6.5,
        }
    ]

    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "result": "contradicts",
            "hit_index": 0,
            "clause": "Official letter VTU/BGM/Reg(E)/PS/letters/2026-2027/1283 dated 04.11.2026",
        },
    )

    res = verifier.verify(claim, hits)
    assert res["result"] == "contradicts"
    assert res["circular_no"] == "VTU/BGM/Reg(E)/PS/letters/2026-2027/1283"
    assert res["file"] == "letter_1283.pdf"
    assert res["page"] == 1


def test_verify_made_up_notice_empty_hits_and_insufficient_hits_not_found(monkeypatch):
    claim = {
        "event": "auto-promotion",
        "exam": "all semester examinations",
        "new_date": None,
        "circular_no": "ABC-123",
        "issuer": "VTU",
        "notice_date": "1980-01-01",
    }

    # Case 1: Empty hits -> not_found without invoking LLM
    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        return {}

    monkeypatch.setattr(verifier, "chat_json", fail_if_called)
    assert verifier.verify(claim, []) == {
        "result": "not_found",
        "circular_no": None,
        "file": None,
        "page": None,
        "clause": None,
    }
    assert called is False

    # Case 2: Unrelated hits -> LLM returns not_found
    unrelated_hits = [
        {
            "text": "Holiday circular for Republic Day celebration at campus.",
            "circular_no": "VTU/BGM/2026-2027/101",
            "date": "2026-01-20",
            "file": "holiday.pdf",
            "page": 1,
            "score": 0.4,
        }
    ]
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "result": "not_found",
            "hit_index": None,
            "clause": None,
        },
    )
    assert verifier.verify(claim, unrelated_hits) == {
        "result": "not_found",
        "circular_no": None,
        "file": None,
        "page": None,
        "clause": None,
    }


def test_verify_rejects_invented_hit_index_and_falls_back_to_hit_text(monkeypatch):
    claim = {"event": "timetable", "exam": "5th sem", "new_date": "2026-09-01"}
    hits = [
        {
            "text": "Official timetable for 5th sem begins 2026-09-01.",
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "date": "2026-08-22",
            "file": "tt_870.pdf",
            "page": 3,
            "score": 5.0,
        }
    ]

    # Out-of-range hit_index with ungrounded clause -> must not invent evidence
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "result": "supports",
            "hit_index": 99,
            "clause": "Invented clause not present anywhere.",
        },
    )
    assert verifier.verify(claim, hits)["result"] == "not_found"

    # Valid hit_index (string digit) with paraphrased clause -> falls back to hit text
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "result": "supports",
            "hit_index": "0",
            "clause": "Paraphrased summary not verbatim in hit.",
        },
    )
    res = verifier.verify(claim, hits)
    assert res["result"] == "supports"
    assert res["clause"] == "Official timetable for 5th sem begins 2026-09-01."


# ---------------------------------------------------------------------------
# End-to-end pipeline integration tests with P3 modules (mocking search & LLM)
# ---------------------------------------------------------------------------


def test_pipeline_with_p3_real_altered_and_made_up_notices(monkeypatch):
    # 1. Real matching notice -> Verified
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "event": "application for various documents",
            "exam": None,
            "new_date": None,
            "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
            "issuer": "VTU",
            "notice_date": "2026-08-10",
        },
    )
    monkeypatch.setattr(
        pipeline,
        "search",
        lambda q: [
            {
                "text": "Circular VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 dated 10.08.2026 regarding application for various documents.",
                "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
                "date": "2026-08-10",
                "file": "c781.pdf",
                "page": 1,
                "score": 9.0,
            }
        ],
    )
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "result": "supports",
            "hit_index": 0,
            "clause": "Circular VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 dated 10.08.2026",
        },
    )
    res_real = pipeline.verify_notice(
        "VTU Circular VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 dated 10.08.2026 regarding application for various documents."
    )
    assert res_real["verdict"] == "Verified"
    assert res_real["claim"]["notice_date"] == "2026-08-10"

    # 2. Altered date -> Contradicted
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "event": "postponement",
            "exam": "3rd sem",
            "new_date": "2026-12-25",
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "issuer": "VTU",
            "notice_date": "2026-08-22",
        },
    )
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "result": "contradicts",
            "hit_index": 0,
            "clause": "Exams postponed to 15.12.2026",
        },
    )
    monkeypatch.setattr(
        pipeline,
        "search",
        lambda q: [
            {
                "text": "Exams postponed to 15.12.2026 under VTU/Exam/QPDS/CW(1)/2026-2027/870.",
                "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
                "date": "2026-08-22",
                "file": "c870.pdf",
                "page": 1,
                "score": 8.0,
            }
        ],
    )
    res_altered = pipeline.verify_notice(
        "VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026: 3rd sem exams postponed to 25.12.2026."
    )
    assert res_altered["verdict"] == "Contradicted"

    # 3. Made-up notice -> Unverified (never Contradicted when not_found)
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "event": "auto-promotion",
            "exam": "all semester",
            "new_date": None,
            "circular_no": "ABC-123",
            "issuer": "VTU",
            "notice_date": "1980-01-01",
        },
    )
    monkeypatch.setattr(pipeline, "search", lambda q: [])
    res_fake = pipeline.verify_notice(
        "URGENT VTU NOTICE: All students auto-promoted! Circular ABC-123 dated 01.01.1980."
    )
    assert res_fake["verdict"] == "Unverified"
    assert res_fake["evidence"]["result"] == "not_found"


def test_pipeline_verify_timeout_returns_unverified_with_error_never_verified(
    monkeypatch,
):
    monkeypatch.setattr(
        pipeline,
        "extract_claim",
        lambda msg: {
            "event": "postponement",
            "exam": "5th sem",
            "new_date": "2026-12-20",
            "circular_no": "VTU/EXAM/2026/125",
            "issuer": "VTU",
            "notice_date": "2026-12-06",
        },
    )
    monkeypatch.setattr(
        pipeline,
        "search",
        lambda q: [
            {
                "text": "Official circular clause.",
                "circular_no": "VTU/EXAM/2026/125",
                "date": "2026-12-06",
                "file": "c125.pdf",
                "page": 1,
                "score": 8.0,
            }
        ],
    )
    dummy = _DummyClient(exc=httpx.ReadTimeout("timed out"))
    monkeypatch.setattr(ollama, "Client", lambda host=None, timeout=None: dummy)

    res = pipeline.verify_notice("Sample notice")
    assert res["verdict"] == "Unverified"
    assert res["evidence"] == {}
    assert "verify" in res["error"].lower()
    assert "timed out" in res["error"].lower()
