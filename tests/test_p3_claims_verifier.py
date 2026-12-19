"""Unit tests for P3 modules: core/llm.py, core/claim_extractor.py, core/verifier.py."""
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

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
    assert call["keep_alive"] == llm.OLLAMA_KEEP_ALIVE
    assert call["options"] == {
        "temperature": 0,
        "num_predict": llm.OLLAMA_NUM_PREDICT,
        "num_ctx": llm.OLLAMA_NUM_CTX,
    }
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
        "Hey guys, VTU just moved our fifth sem internals to next Friday "
        "Dec 18 2026 under ref VTU/EXAM/2026/125."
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
        "is_negated",
    }
    assert claim == {
        "event": "postponement",
        "exam": "3rd sem",
        "new_date": "2026-12-12",
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "issuer": "VTU",
        "notice_date": "2026-08-10",
        "is_negated": False,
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
        "is_negated": False,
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
    # Unlabeled / 'from' date must not become notice_date even if LLM returns it
    unlabeled_msg = "VTU message from 4th November, 2026: exams moved to 2026-02-30."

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
    claim_mismatch = claim_extractor.extract_claim(unlabeled_msg)
    assert claim_mismatch["new_date"] is None
    assert claim_mismatch["notice_date"] is None

    # Explicit issue-date label with month name must extract normalized notice_date
    labeled_msg = "VTU Circular dated 4th November, 2026: exams moved to 2026-02-30."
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
    claim_match = claim_extractor.extract_claim(labeled_msg)
    assert claim_match["new_date"] is None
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
        "is_negated": False,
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


# ---------------------------------------------------------------------------
# Phase 2, 3, 5 regression tests: circular separation, 1-LLM call, logging
# ---------------------------------------------------------------------------


def test_phase2_exact_notice_separates_circular_no_from_exam(monkeypatch):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("LLM should not be called for deterministic notice")

    monkeypatch.setattr(claim_extractor, "chat_json", fail_if_called)

    message = (
        "exams under VTU/Exam/QPDS/CW(1)/2026-2027/870 originally scheduled "
        "for 22.08.2026 are postponed to 15.12.2026"
    )
    claim = claim_extractor.extract_claim(message)
    assert claim == {
        "event": "postponement",
        "exam": None,
        "new_date": "2026-12-15",
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
    }


def test_llm_fallback_rejects_circular_in_exam_and_preserves_full_circular(monkeypatch):
    message = (
        "Heads up: exams under VTU/Exam/QPDS/CW(1)/2026-2027/870 "
        "scheduled around August moved to next week."
    )
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "event": "postponement",
            "exam": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "new_date": None,
            "circular_no": "870",
            "issuer": "VTU",
            "notice_date": None,
        },
    )

    claim = claim_extractor.extract_claim(message)
    assert claim["exam"] is None
    assert claim["circular_no"] == "VTU/Exam/QPDS/CW(1)/2026-2027/870"


def test_extract_claim_exam_and_circular_variants(monkeypatch):
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: pytest.fail("Unexpected LLM call on structured notice"),
    )

    # Actual exam name + circular number
    c1 = claim_extractor.extract_claim(
        "VTU Notification: 3rd sem BE exams under VTU/Exam/QPDS/CW(1)/2026-2027/870 "
        "scheduled for 22.08.2026 are postponed to 15.12.2026."
    )
    assert c1["exam"] == "3rd sem BE"
    assert c1["circular_no"] == "VTU/Exam/QPDS/CW(1)/2026-2027/870"
    assert c1["new_date"] == "2026-12-15"
    assert c1["notice_date"] is None

    # Circular number with brackets/spaces + no exam name
    c2 = claim_extractor.extract_claim(
        "VTU Circular VTU/BGM/Reg(E)/PS/June-July 26/2025-2026/1042 "
        "dated 23-09-2026: Timetable notification."
    )
    assert c2["exam"] is None
    assert c2["circular_no"] == "VTU/BGM/Reg(E)/PS/June-July 26/2025-2026/1042"
    assert c2["notice_date"] == "2026-09-23"

    # Exam name + no circular number
    c3 = claim_extractor.extract_claim("3rd sem exams postponed to 12 Dec 2026")
    assert c3["exam"] == "3rd sem"
    assert c3["circular_no"] is None
    assert c3["new_date"] == "2026-12-12"
    assert c3["notice_date"] is None

    # Notice without postponement date, with explicit notice date
    c4 = claim_extractor.extract_claim(
        "VTU Circular VTU/EXAM/2026/125 dated 06/12/2026: "
        "5th sem exams postponed until further notice."
    )
    assert c4["exam"] == "5th sem"
    assert c4["circular_no"] == "VTU/EXAM/2026/125"
    assert c4["new_date"] is None
    assert c4["notice_date"] == "2026-12-06"


@pytest.mark.parametrize(
    "raw_date, expected",
    [
        ("2026-12-15", "2026-12-15"),
        ("15.12.2026", "2026-12-15"),
        ("15/12/2026", "2026-12-15"),
        ("15-12-2026", "2026-12-15"),
        ("15th Dec 2026", "2026-12-15"),
        ("Dec 15, 2026", "2026-12-15"),
    ],
)
def test_extract_claim_supports_multiple_date_formats(monkeypatch, raw_date, expected):
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: pytest.fail("Unexpected LLM call"),
    )
    claim = claim_extractor.extract_claim(
        f"VTU 4th sem exams postponed to {raw_date}."
    )
    assert claim["new_date"] == expected


def test_pipeline_uses_single_llm_call_for_structured_notice(monkeypatch):
    llm_calls = []

    class _CountingClient:
        def chat(self, **kwargs):
            llm_calls.append(kwargs)
            return SimpleNamespace(
                message=SimpleNamespace(
                    content=(
                        '{"result":"supports","hit_index":0,'
                        '"clause":"Examinations scheduled for 22.08.2026 are postponed to 15.12.2026."}'
                    )
                )
            )

    monkeypatch.setattr(ollama, "Client", lambda host=None, timeout=None: _CountingClient())
    monkeypatch.setattr(
        pipeline,
        "search",
        lambda q: [
            {
                "text": "VTU/Exam/QPDS/CW(1)/2026-2027/870: Examinations scheduled for 22.08.2026 are postponed to 15.12.2026.",
                "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
                "date": "2026-08-22",
                "file": "qpds_870.pdf",
                "page": 1,
                "score": 9.0,
            }
        ],
    )

    res = pipeline.verify_notice(
        "exams under VTU/Exam/QPDS/CW(1)/2026-2027/870 originally scheduled for 22.08.2026 are postponed to 15.12.2026"
    )
    assert res["verdict"] == "Verified"
    assert len(llm_calls) == 1


def test_p3_performance_timing_logs_without_exposing_notice_text(monkeypatch, caplog):
    secret_notice = "CONFIDENTIAL_NOTICE_BODY VTU 3rd sem exams postponed to 12 Dec 2026"
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "result": "supports",
            "hit_index": 0,
            "clause": "Official clause text",
        },
    )

    with caplog.at_level(logging.INFO):
        claim = claim_extractor.extract_claim(secret_notice)
        verifier.verify(
            claim,
            [
                {
                    "text": "Official clause text",
                    "circular_no": "VTU/EXAM/2026/125",
                    "date": "2026-12-06",
                    "file": "c125.pdf",
                    "page": 1,
                    "score": 9.0,
                }
            ],
        )

    messages = [rec.getMessage() for rec in caplog.records]
    assert any("[P3 PERFORMANCE] extract_claim:" in m and "seconds" in m for m in messages)
    assert any("[P3 PERFORMANCE] verify:" in m and "seconds" in m for m in messages)
    assert all("CONFIDENTIAL_NOTICE_BODY" not in m for m in messages)


@pytest.mark.parametrize(
    "negated_notice",
    [
        "3rd sem exams are NOT postponed",
        "Exams are not cancelled.",
        "No postponement has been announced.",
        "Exams have never been rescheduled.",
        "Rumours about exam cancellation are false.",
    ],
)
def test_negated_statements_extract_deterministically_without_positive_event(
    monkeypatch, negated_notice
):
    llm_calls = []

    def fail_chat_json(prompt, system_prompt=None):
        llm_calls.append(prompt)
        raise AssertionError("Clear negated notice should extract deterministically without LLM")

    monkeypatch.setattr(claim_extractor, "chat_json", fail_chat_json)

    claim = claim_extractor.extract_claim(negated_notice)
    assert len(llm_calls) == 0
    assert claim["is_negated"] is True
    assert claim["event"] not in {"postponement", "cancellation", "reschedule", "auto-promotion"}
    assert claim["new_date"] is None


def test_ambiguous_negated_statements_trigger_llm_fallback_and_block_positive_event(
    monkeypatch,
):
    llm_calls = []

    def fake_chat_json(prompt, system_prompt=None):
        llm_calls.append(prompt)
        # Even if an LLM mistakenly emits a bare positive event, the guard must reject it
        return {
            "event": "postponement",
            "exam": "3rd sem",
            "new_date": "2026-12-15",
            "circular_no": None,
            "issuer": None,
            "notice_date": None,
        }

    monkeypatch.setattr(claim_extractor, "chat_json", fake_chat_json)

    claim = claim_extractor.extract_claim(
        "Clarification: Do not follow old schedule; notice is not fake regarding 15.12.2026."
    )
    assert len(llm_calls) == 1
    assert claim["is_negated"] is True
    assert claim["event"] not in {"postponement", "cancellation", "reschedule", "auto-promotion"}
    assert claim["new_date"] is None


def test_negated_statement_preserves_explicit_negated_llm_label_and_never_false_verifies(
    monkeypatch,
):
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "event": "no postponement",
            "exam": "3rd sem",
            "new_date": None,
            "circular_no": None,
            "issuer": "VTU",
            "notice_date": None,
        },
    )
    monkeypatch.setattr(
        pipeline,
        "search",
        lambda q: [
            {
                "text": "VTU Official Circular: 3rd sem exams are postponed to 15.12.2026.",
                "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
                "date": "2026-08-22",
                "file": "qpds_870.pdf",
                "page": 1,
                "score": 8.5,
            }
        ],
    )
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: pytest.fail("Verifier LLM must not be called for negated claim"),
    )

    res = pipeline.verify_notice("3rd sem exams are NOT postponed")
    assert res["claim"]["event"] == "no postponement"
    assert res["claim"]["is_negated"] is True
    assert res["evidence"]["result"] == "not_found"
    assert res["verdict"] == "Unverified"


@pytest.mark.parametrize(
    "llm_event_value",
    [
        "postponement",
        None,
        "no postponement",
    ],
)
def test_negated_notice_with_matching_circular_and_date_never_supports(
    monkeypatch, llm_event_value
):
    notice = (
        "VTU Circular No. VTU/Exam/QPDS/CW(1)/2026-2027/870: "
        "3rd sem exams are NOT postponed to 15.12.2026."
    )
    affirmative_hits = [
        {
            "text": (
                "VTU Circular No. VTU/Exam/QPDS/CW(1)/2026-2027/870: "
                "3rd sem exams are postponed to 15.12.2026."
            ),
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "date": "2026-08-22",
            "file": "qpds_870.pdf",
            "page": 1,
            "score": 9.5,
        }
    ]

    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "event": llm_event_value,
            "exam": "3rd sem",
            "new_date": "2026-12-15",
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "issuer": "VTU",
            "notice_date": None,
            "is_negated": False,  # LLM attempt to override must be ignored
        },
    )
    monkeypatch.setattr(pipeline, "search", lambda q: affirmative_hits)
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "result": "supports",
            "hit_index": 0,
            "clause": "3rd sem exams are postponed to 15.12.2026.",
        },
    )

    claim = claim_extractor.extract_claim(notice)
    assert claim["is_negated"] is True
    assert claim["event"] != "postponement"

    ver_res = verifier.verify(claim, affirmative_hits)
    assert ver_res["result"] == "not_found"
    assert ver_res["result"] != "supports"

    pipe_res = pipeline.verify_notice(notice)
    assert pipe_res["verdict"] == "Unverified"
    assert pipe_res["verdict"] != "Verified"


def test_normal_positive_postponement_still_supports(monkeypatch):
    notice = (
        "VTU Circular No. VTU/Exam/QPDS/CW(1)/2026-2027/870: "
        "3rd sem exams are postponed to 15.12.2026."
    )
    affirmative_hits = [
        {
            "text": (
                "VTU Circular No. VTU/Exam/QPDS/CW(1)/2026-2027/870: "
                "3rd sem exams are postponed to 15.12.2026."
            ),
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "date": "2026-08-22",
            "file": "qpds_870.pdf",
            "page": 1,
            "score": 9.5,
        }
    ]
    monkeypatch.setattr(pipeline, "search", lambda q: affirmative_hits)
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "result": "supports",
            "hit_index": 0,
            "clause": "3rd sem exams are postponed to 15.12.2026.",
        },
    )

    claim = claim_extractor.extract_claim(notice)
    assert claim["is_negated"] is False
    assert claim["event"] == "postponement"
    assert claim["circular_no"] == "VTU/Exam/QPDS/CW(1)/2026-2027/870"
    assert claim["new_date"] == "2026-12-15"

    ver_res = verifier.verify(claim, affirmative_hits)
    assert ver_res["result"] == "supports"

    pipe_res = pipeline.verify_notice(notice)
    assert pipe_res["verdict"] == "Verified"


def test_positive_notice_with_circular_no_still_uses_deterministic_zero_llm_calls(
    monkeypatch,
):
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: pytest.fail("Positive notice with 'Circular No.' should stay deterministic"),
    )

    claim = claim_extractor.extract_claim(
        "Circular No. VTU/EXAM/2026/125 dated 06.12.2026: "
        "5th sem exams postponed to 20.12.2026."
    )
    assert claim["event"] == "postponement"
    assert claim["circular_no"] == "VTU/EXAM/2026/125"
    assert claim["new_date"] == "2026-12-20"
    assert claim["notice_date"] == "2026-12-06"


@pytest.mark.parametrize(
    "exam_phrase",
    [
        "1st/2nd sem",
        "1st and 2nd semester",
        "3rd/4th semester",
        "1st/2nd/3rd sem BE",
    ],
)
def test_compound_exam_names_preserved_deterministically(monkeypatch, exam_phrase):
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: pytest.fail("Compound exam notice should extract deterministically"),
    )

    claim = claim_extractor.extract_claim(
        f"VTU Circular VTU/EXAM/2026/200 dated 10.12.2026: "
        f"{exam_phrase} examinations postponed to 25.12.2026."
    )
    assert claim["exam"] == exam_phrase
    assert claim["event"] == "postponement"
    assert claim["new_date"] == "2026-12-25"


def test_long_clause_concise_grounding(monkeypatch):
    assert config.DEFAULT_OLLAMA_NUM_PREDICT >= 256

    long_hit_text = (
        "VISVESVARAYA TECHNOLOGICAL UNIVERSITY, BELAGAVI. "
        + ("Additional administrative instructions for examination centers. " * 12)
        + "The 5th semester examinations scheduled for 10.12.2026 are postponed to 20.12.2026."
    )
    hits = [
        {
            "text": long_hit_text,
            "circular_no": "VTU/EXAM/2026/125",
            "date": "2026-12-06",
            "file": "long_125.pdf",
            "page": 1,
            "score": 9.0,
        }
    ]

    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "result": "supports",
            "hit_index": 0,
            "clause": "The 5th semester examinations scheduled for 10.12.2026 are postponed to 20.12.2026.",
        },
    )
    res_ok = verifier.verify(
        {"event": "postponement", "exam": "5th semester", "new_date": "2026-12-20"},
        hits,
    )
    assert res_ok["result"] == "supports"
    assert (
        res_ok["clause"]
        == "The 5th semester examinations scheduled for 10.12.2026 are postponed to 20.12.2026."
    )


def test_truncated_json_from_ollama_returns_unverified(monkeypatch):
    hits = [
        {
            "text": "VTU/EXAM/2026/125: 5th semester examinations postponed to 20.12.2026.",
            "circular_no": "VTU/EXAM/2026/125",
            "date": "2026-12-06",
            "file": "long_125.pdf",
            "page": 1,
            "score": 9.0,
        }
    ]
    monkeypatch.setattr(pipeline, "search", lambda q: hits)
    truncated_resp = SimpleNamespace(
        message=SimpleNamespace(content='{"result":"supports","hit_index":0,"clause":"truncated...')
    )
    dummy = _DummyClient(response=truncated_resp)
    monkeypatch.setattr(ollama, "Client", lambda host=None, timeout=None: dummy)

    res_trunc = pipeline.verify_notice(
        "VTU Circular VTU/EXAM/2026/125 dated 06.12.2026: 5th semester exams postponed to 20.12.2026."
    )
    assert res_trunc["verdict"] == "Unverified"
    assert res_trunc["evidence"] == {}
    assert "error" in res_trunc


# ---------------------------------------------------------------------------
# Quality hardening tests: negation expressions, circulars, multi-hit, errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "negated_notice",
    [
        "Exams have not been postponed.",
        "Exams remain unchanged.",
        "No change in the examination schedule.",
        "The postponement notice is fake.",
        "The cancellation news is incorrect.",
        "There is no official announcement of postponement.",
    ],
)
def test_additional_negation_expressions_never_produce_verified(
    monkeypatch, negated_notice
):
    affirmative_hits = [
        {
            "text": "VTU Circular: Exams are postponed to 15.12.2026.",
            "circular_no": "VTU/EXAM/2026/125",
            "date": "2026-12-06",
            "file": "c125.pdf",
            "page": 1,
            "score": 9.0,
        }
    ]
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "event": "postponement",
            "exam": "exams",
            "new_date": "2026-12-15",
            "circular_no": None,
            "issuer": "VTU",
            "notice_date": None,
            "is_negated": False,
        },
    )
    monkeypatch.setattr(pipeline, "search", lambda q: affirmative_hits)
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: pytest.fail("Verifier LLM must not run for negated claims"),
    )

    claim = claim_extractor.extract_claim(negated_notice)
    assert set(claim.keys()) == set(claim_extractor.CLAIM_FIELDS)
    assert claim["is_negated"] is True
    assert claim["event"] not in {"postponement", "cancellation", "reschedule", "auto-promotion"}

    res = pipeline.verify_notice(negated_notice)
    assert res["verdict"] == "Unverified"
    assert res["evidence"]["result"] == "not_found"


@pytest.mark.parametrize(
    "message, expected_circular",
    [
        (
            "Exams under VTU/Exam/QPDS/CW(1)/2026-2027/870, postponed to 15.12.2026.",
            "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        ),
        (
            "Notification VTU/EXAM/2026-27/123: 5th sem exams postponed to 20.12.2026.",
            "VTU/EXAM/2026-27/123",
        ),
        (
            "Circular No. 123/2026: 3rd sem exams postponed to 15.12.2026.",
            "123/2026",
        ),
        (
            "Ref. No. VTU/2026/EXAM/123; 4th sem exams postponed to 18.12.2026.",
            "VTU/2026/EXAM/123",
        ),
        (
            "Circular dated 06/12/2026: 5th sem exams postponed to 20.12.2026.",
            None,
        ),
    ],
)
def test_realistic_vtu_circular_formats_extracted_cleanly(
    monkeypatch, message, expected_circular
):
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: pytest.fail("Structured circular notice should not invoke LLM"),
    )

    claim = claim_extractor.extract_claim(message)
    assert claim["circular_no"] == expected_circular
    assert claim["is_negated"] is False


def test_verify_multiple_hits_conflicting_dates_grounds_exact_hit(monkeypatch):
    claim = {
        "event": "postponement",
        "exam": "3rd sem",
        "new_date": "2026-12-25",
        "circular_no": "VTU/EXAM/2026-27/123",
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
    }
    hits = [
        {
            "text": "VTU/EXAM/2026-27/100: 1st sem examinations scheduled for 10.12.2026.",
            "circular_no": "VTU/EXAM/2026-27/100",
            "date": "2026-11-20",
            "file": "c100.pdf",
            "page": 1,
            "score": 6.0,
        },
        {
            "text": "VTU/EXAM/2026-27/123: 3rd sem examinations are postponed to 15.12.2026.",
            "circular_no": "VTU/EXAM/2026-27/123",
            "date": "2026-12-01",
            "file": "c123.pdf",
            "page": 2,
            "score": 9.4,
        },
    ]

    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "result": "contradicts",
            "hit_index": 1,
            "clause": "3rd sem examinations are postponed to 15.12.2026.",
        },
    )

    res = verifier.verify(claim, hits)
    assert set(res.keys()) == {"result", "circular_no", "file", "page", "clause"}
    assert res == {
        "result": "contradicts",
        "circular_no": "VTU/EXAM/2026-27/123",
        "file": "c123.pdf",
        "page": 2,
        "clause": "3rd sem examinations are postponed to 15.12.2026.",
    }


@pytest.mark.parametrize(
    "client_kwargs",
    [
        {"exc": httpx.ConnectError("Connection refused")},
        {"exc": httpx.ReadTimeout("Request timed out")},
        {"response": SimpleNamespace(message=SimpleNamespace(content="not json"))},
        {"response": SimpleNamespace(message=SimpleNamespace(content='{"result":"supports"'))},
        {"exc": ollama.ResponseError("model 'missing:model' not found", status_code=404)},
        {"response": SimpleNamespace(message=SimpleNamespace(content=""))},
    ],
)
def test_pipeline_llm_failures_never_return_verified(monkeypatch, client_kwargs):
    monkeypatch.setattr(
        pipeline,
        "search",
        lambda q: [
            {
                "text": "VTU/EXAM/2026-27/123: 3rd sem exams postponed to 15.12.2026.",
                "circular_no": "VTU/EXAM/2026-27/123",
                "date": "2026-12-01",
                "file": "c123.pdf",
                "page": 1,
                "score": 9.0,
            }
        ],
    )
    dummy = _DummyClient(**client_kwargs)
    monkeypatch.setattr(ollama, "Client", lambda host=None, timeout=None: dummy)

    res = pipeline.verify_notice(
        "VTU Circular VTU/EXAM/2026-27/123: 3rd sem exams postponed to 15.12.2026."
    )
    assert res["verdict"] == "Unverified"
    assert res["evidence"] == {}
    assert res["error"]


@pytest.mark.parametrize(
    "notice, candidate_iso",
    [
        (
            "Hey guys, VTU just pushed fifth sem internals to next Friday Dec 18 2026 under ref VTU/EXAM/2026/125.",
            "2026-12-18",
        ),
        (
            "VTU 3rd sem examinations scheduled for 22.08.2026 notice.",
            "2026-08-22",
        ),
        (
            "VTU exams postponed to 15.12.2026.",
            "2026-12-15",
        ),
        (
            "VTU exams rescheduled to 20.12.2026.",
            "2026-12-20",
        ),
        (
            "VTU exams commencing from 10.12.2026.",
            "2026-12-10",
        ),
    ],
)
def test_non_issue_dates_never_become_notice_date_even_if_llm_returns_them(
    monkeypatch, notice, candidate_iso
):
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "event": "postponement",
            "exam": "3rd sem",
            "new_date": candidate_iso,
            "circular_no": None,
            "issuer": "VTU",
            "notice_date": candidate_iso,
        },
    )

    claim = claim_extractor.extract_claim(notice)
    assert claim["notice_date"] is None
    assert claim["new_date"] == candidate_iso


@pytest.mark.parametrize(
    "issue_prefix, expected_issue_date",
    [
        ("Notice dated 06.12.2026", "2026-12-06"),
        ("Circular dated 06-12-2026", "2026-12-06"),
        ("Issued on 06/12/2026", "2026-12-06"),
        ("Date of issue: 2026-12-06", "2026-12-06"),
        ("Dated: 6 December 2026", "2026-12-06"),
    ],
)
def test_explicit_issue_date_and_different_new_date_separated_cleanly(
    monkeypatch, issue_prefix, expected_issue_date
):
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: pytest.fail("Explicit notice should extract deterministically"),
    )

    claim = claim_extractor.extract_claim(
        f"{issue_prefix}. VTU Circular VTU/EXAM/2026/125: "
        f"5th sem exams scheduled for 10.12.2026 are postponed to 20.12.2026."
    )
    assert claim["notice_date"] == expected_issue_date
    assert claim["new_date"] == "2026-12-20"
    assert claim["circular_no"] == "VTU/EXAM/2026/125"


# ---------------------------------------------------------------------------
# JSON retry reliability, top-2 hit limiting, and LLM timing log tests
# ---------------------------------------------------------------------------


def test_llm_valid_json_first_attempt_no_retry_and_logs_timing(monkeypatch, caplog):
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b-instruct")
    calls = []

    class _SingleSuccessClient:
        def chat(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                message=SimpleNamespace(content='{"result":"supports","hit_index":0,"clause":"ok"}')
            )

    monkeypatch.setattr(ollama, "Client", lambda host=None, timeout=None: _SingleSuccessClient())

    with caplog.at_level(logging.INFO):
        out = llm.chat_json("Verify claim", system_prompt="Return JSON.")

    assert out == {"result": "supports", "hit_index": 0, "clause": "ok"}
    assert len(calls) == 1
    assert calls[0]["model"] == "qwen2.5:3b-instruct"
    assert calls[0]["format"] == "json"

    info_logs = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.INFO]
    warn_logs = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING]
    assert warn_logs == []
    assert any(
        "[P3 TIMING] Ollama generation:" in m
        and "qwen2.5:3b-instruct" in m
        and "retried=False" in m
        for m in info_logs
    )
    assert any(
        "[P3 TIMING] JSON parsing/retry:" in m
        and "retried=False" in m
        and "succeeded_first_attempt" in m
        for m in info_logs
    )


def test_verifier_malformed_json_first_attempt_logs_raw_and_retries_once_succeeds(
    monkeypatch, caplog
):
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b-instruct")
    malformed_raw = '{"result":"supports" "hit_index":0,"clause":"3rd sem postponed"}'
    calls = []
    replies = iter(
        [
            SimpleNamespace(message=SimpleNamespace(content=malformed_raw)),
            SimpleNamespace(
                message=SimpleNamespace(
                    content='{"result":"supports","hit_index":0,"clause":"3rd sem exams postponed to 15.12.2026."}'
                )
            ),
            SimpleNamespace(message=SimpleNamespace(content='{"result":"should_not_be_called"}')),
        ]
    )

    class _RetrySuccessClient:
        def chat(self, **kwargs):
            calls.append(kwargs)
            return next(replies)

    monkeypatch.setattr(ollama, "Client", lambda host=None, timeout=None: _RetrySuccessClient())

    claim = {
        "event": "postponement",
        "exam": "3rd sem",
        "new_date": "2026-12-15",
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
    }
    hits = [
        {
            "text": "VTU/Exam/QPDS/CW(1)/2026-2027/870: 3rd sem exams postponed to 15.12.2026.",
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "date": "2026-08-22",
            "file": "2026-08_timetable_02.pdf",
            "page": 1,
            "score": 0.9,
        }
    ]

    with caplog.at_level(logging.INFO):
        res = verifier.verify(claim, hits)

    assert res == {
        "result": "supports",
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "file": "2026-08_timetable_02.pdf",
        "page": 1,
        "clause": "3rd sem exams postponed to 15.12.2026.",
    }
    assert len(calls) == 2
    assert calls[0]["model"] == "qwen2.5:3b-instruct"
    assert calls[1]["model"] == "qwen2.5:3b-instruct"
    assert calls[0]["format"] == "json"
    assert calls[1]["format"] == "json"
    assert "valid" in calls[1]["messages"][1]["content"].lower()
    assert "json" in calls[1]["messages"][0]["content"].lower()

    warn_logs = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING]
    info_logs = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.INFO]
    assert any(malformed_raw in w and "Expecting ',' delimiter" in w for w in warn_logs)
    assert any(
        "[P3 TIMING] JSON parsing/retry:" in m
        and "qwen2.5:3b-instruct" in m
        and "retried=True" in m
        and "succeeded_on_retry" in m
        for m in info_logs
    )


def test_malformed_json_twice_retries_only_once_logs_and_returns_unverified(
    monkeypatch, caplog
):
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b-instruct")
    raw1 = '{"result":"supports" "hit_index":0}'
    raw2 = '{"result": broken json'
    calls = []
    replies = iter(
        [
            SimpleNamespace(message=SimpleNamespace(content=raw1)),
            SimpleNamespace(message=SimpleNamespace(content=raw2)),
            SimpleNamespace(message=SimpleNamespace(content='{"result":"supports"}')),
        ]
    )

    class _DoubleFailClient:
        def chat(self, **kwargs):
            calls.append(kwargs)
            return next(replies)

    monkeypatch.setattr(ollama, "Client", lambda host=None, timeout=None: _DoubleFailClient())
    monkeypatch.setattr(
        pipeline,
        "search",
        lambda q: [
            {
                "text": "VTU/Exam/QPDS/CW(1)/2026-2027/870: 3rd sem exams postponed to 15.12.2026.",
                "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
                "date": "2026-08-22",
                "file": "2026-08_timetable_02.pdf",
                "page": 1,
                "score": 0.9,
            }
        ],
    )

    with caplog.at_level(logging.INFO):
        res = pipeline.verify_notice(
            "Exams under VTU/Exam/QPDS/CW(1)/2026-2027/870 are postponed to 15.12.2026."
        )

    assert len(calls) == 2  # Exactly one retry, never a 3rd call
    assert calls[0]["format"] == "json"
    assert calls[1]["format"] == "json"
    assert res["verdict"] == "Unverified"
    assert res["evidence"] == {}
    assert "error" in res

    warn_logs = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.WARNING]
    info_logs = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.INFO]
    assert any(raw1 in w for w in warn_logs)
    assert any(raw2 in w for w in warn_logs)
    assert any("[P3 TIMING] JSON parsing/retry:" in m and "failed_after_retry" in m for m in info_logs)
    assert any("[P3 PERFORMANCE] verify:" in m and "seconds" in m for m in info_logs)


@pytest.mark.parametrize(
    "exc_to_raise, expected_exc_cls",
    [
        (httpx.ReadTimeout("timed out"), LLMConnectionError),
        (httpx.ConnectError("refused"), LLMConnectionError),
        (ollama.ResponseError("model not found", status_code=404), LLMResponseError),
    ],
)
def test_non_parse_errors_do_not_trigger_json_retry(
    monkeypatch, caplog, exc_to_raise, expected_exc_cls
):
    dummy = _DummyClient(exc=exc_to_raise)
    monkeypatch.setattr(ollama, "Client", lambda host=None, timeout=None: dummy)

    with caplog.at_level(logging.INFO):
        with pytest.raises(expected_exc_cls):
            llm.chat_json("Verify")

    assert len(dummy.calls) == 1
    info_logs = [rec.getMessage() for rec in caplog.records if rec.levelno == logging.INFO]
    assert any("[P3 TIMING] Ollama generation:" in m and "retried=False" in m for m in info_logs)


def test_verifier_limits_prompt_to_top_2_ranked_hits_preserving_order(monkeypatch):
    import json as _json

    captured = {}

    def fake_chat_json(prompt, system_prompt=None):
        captured["payload"] = _json.loads(prompt)
        return {
            "result": "supports",
            "hit_index": 0,
            "clause": "Rank 0 circular text for 3rd sem",
        }

    monkeypatch.setattr(verifier, "chat_json", fake_chat_json)

    five_hits = [
        {
            "text": f"Rank {i} circular text for 3rd sem",
            "circular_no": f"CIRC/{i}",
            "date": f"2026-08-0{i + 1}",
            "file": f"rank_{i}.pdf",
            "page": i + 1,
            "score": 1.0 - (i * 0.1),
        }
        for i in range(5)
    ]
    claim = {"event": "postponement", "exam": "3rd sem", "is_negated": False}

    res = verifier.verify(claim, five_hits)

    sent_hits = captured["payload"]["hits"]
    assert len(sent_hits) == 2
    assert [h["index"] for h in sent_hits] == [0, 1]
    assert [h["file"] for h in sent_hits] == ["rank_0.pdf", "rank_1.pdf"]
    assert res["file"] == "rank_0.pdf"
    assert res["circular_no"] == "CIRC/0"

    # Also prove hit_index >= 2 is rejected as out-of-bounds of the top-2 slice
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "result": "supports",
            "hit_index": 2,
            "clause": "Rank 2 circular text",
        },
    )
    res_oob = verifier.verify(claim, five_hits)
    assert res_oob["result"] == "not_found"


def test_verifier_handles_zero_and_one_hit_cleanly(monkeypatch):
    import json as _json

    claim = {"event": "postponement", "exam": "3rd sem", "is_negated": False}

    # Zero hits: skips LLM completely
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: pytest.fail("LLM must not be called for 0 hits"),
    )
    assert verifier.verify(claim, [])["result"] == "not_found"

    # One hit: passes 1 hit and verifies normally
    captured = {}

    def fake_one_hit_chat(prompt, system_prompt=None):
        captured["payload"] = _json.loads(prompt)
        return {
            "result": "supports",
            "hit_index": 0,
            "clause": "Official clause for 1 hit (3rd sem)",
        }

    monkeypatch.setattr(verifier, "chat_json", fake_one_hit_chat)
    one_hit = [
        {
            "text": "Official clause for 1 hit (3rd sem)",
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "date": "2026-08-22",
            "file": "2026-08_timetable_02.pdf",
            "page": 1,
            "score": 0.95,
        }
    ]
    res = verifier.verify(claim, one_hit)
    assert len(captured["payload"]["hits"]) == 1
    assert res["result"] == "supports"
    assert res["file"] == "2026-08_timetable_02.pdf"


def test_verifier_compacts_long_hit_text_while_keeping_relevant_tail_clause(monkeypatch):
    import json as _json

    captured = {}

    def fake_chat(prompt, system_prompt=None):
        captured["payload"] = _json.loads(prompt)
        return {
            "result": "supports",
            "hit_index": 0,
            "clause": "3rd semester examinations scheduled for 22.08.2026 are postponed to 15.12.2026.",
        }

    monkeypatch.setattr(verifier, "chat_json", fake_chat)

    long_text = (
        "VISVESVARAYA TECHNOLOGICAL UNIVERSITY BELAGAVI. "
        + ("General instruction for affiliated engineering colleges regarding invigilation duties. " * 15)
        + "3rd semester examinations scheduled for 22.08.2026 are postponed to 15.12.2026."
    )
    assert len(long_text) > verifier.MAX_HIT_TEXT_CHARS

    hits = [
        {
            "text": long_text,
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "date": "2026-08-22",
            "file": "2026-08_timetable_02.pdf",
            "page": 1,
            "score": 0.95,
        }
    ]
    claim = {
        "event": "postponement",
        "exam": "3rd sem",
        "new_date": "2026-12-15",
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "is_negated": False,
    }

    res = verifier.verify(claim, hits)
    compacted_sent = captured["payload"]["hits"][0]["text"]
    assert len(compacted_sent) <= verifier.MAX_HIT_TEXT_CHARS
    assert "3rd semester examinations scheduled for 22.08.2026 are postponed to 15.12.2026." in compacted_sent
    assert res["result"] == "supports"


def test_real_ollama_client_is_cached_and_reused_across_calls(monkeypatch):
    created = []

    class _CountingRealClient:
        def __init__(self, host=None, timeout=None):
            created.append((host, timeout))

    llm._CLIENT_CACHE.clear()
    try:
        monkeypatch.setattr(llm, "_REAL_OLLAMA_CLIENT_CLS", _CountingRealClient)
        monkeypatch.setattr(ollama, "Client", _CountingRealClient)
        monkeypatch.setattr(llm, "_fast_connect_url", lambda url: url)

        c1 = llm._get_ollama_client("http://localhost:11434", 180.0)
        c2 = llm._get_ollama_client("http://localhost:11434", 180.0)
        c3 = llm._get_ollama_client("http://localhost:11434", 90.0)

        assert c1 is c2
        assert c1 is not c3
        assert created == [
            ("http://localhost:11434", 180.0),
            ("http://localhost:11434", 90.0),
        ]
    finally:
        llm._CLIENT_CACHE.clear()


def test_warmup_model_uses_configured_model_and_handles_failure(monkeypatch):
    calls = []

    class _WarmClient:
        def chat(self, **kwargs):
            calls.append(kwargs)
            return {}

    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b-instruct")
    monkeypatch.setattr(ollama, "Client", lambda host=None, timeout=None: _WarmClient())
    assert llm.warmup_model() is True
    assert len(calls) == 1
    assert calls[0]["model"] == "qwen2.5:3b-instruct"
    assert calls[0]["messages"] == []
    assert calls[0]["keep_alive"] == llm.OLLAMA_KEEP_ALIVE

    class _FailWarmClient:
        def chat(self, **kwargs):
            raise httpx.ConnectError("down")

    monkeypatch.setattr(ollama, "Client", lambda host=None, timeout=None: _FailWarmClient())
    assert llm.warmup_model() is False


def test_fast_connect_url_switches_localhost_to_ipv4_when_reachable(monkeypatch):
    class _DummySock:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(llm.socket, "create_connection", lambda addr, timeout=None: _DummySock())
    assert llm._fast_connect_url("http://localhost:11434") == "http://127.0.0.1:11434"
    assert llm._fast_connect_url("http://example.com:11434") == "http://example.com:11434"


@pytest.mark.parametrize(
    "notice, expected_new_date",
    [
        (
            "VTU Circular VTU/EXAM/2026/125: 3rd sem exams postponed from 10.12.2026 to 20.12.2026.",
            "2026-12-20",
        ),
        (
            "VTU Notification: 5th sem exams rescheduled from 05.12.2026 to 15.12.2026.",
            "2026-12-15",
        ),
    ],
)
def test_extract_claim_from_to_date_range_picks_new_date_not_old_date(
    monkeypatch, notice, expected_new_date
):
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: pytest.fail("Explicit from/to notice should extract deterministically"),
    )

    claim = claim_extractor.extract_claim(notice)
    assert claim["new_date"] == expected_new_date
    assert claim["notice_date"] is None


def test_verifier_compacts_newline_separated_table_hits_without_periods(monkeypatch):
    import json as _json

    captured = {}

    def fake_chat(prompt, system_prompt=None):
        captured["payload"] = _json.loads(prompt)
        return {
            "result": "supports",
            "hit_index": 0,
            "clause": "09 21CS55 15.12.2026 3rd sem postponed to 15.12.2026",
        }

    monkeypatch.setattr(verifier, "chat_json", fake_chat)

    table_lines = [
        "VTU/Exam/QPDS/CW(1)/2026-2027/870 Revised Time Table",
        *[f"0{i} COURSE{i} scheduled on 22.08.2026 morning session" for i in range(1, 9)],
        "09 21CS55 15.12.2026 3rd sem postponed to 15.12.2026",
    ]
    table_text = "\n".join(table_lines)
    assert "." not in table_text.replace("22.08.2026", "").replace("15.12.2026", "")
    assert len(table_text) > verifier.MAX_HIT_TEXT_CHARS

    hits = [
        {
            "text": table_text,
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "date": "2026-08-22",
            "file": "2026-08_timetable_02.pdf",
            "page": 1,
        }
    ]
    claim = {
        "event": "postponement",
        "exam": "3rd sem",
        "new_date": "2026-12-15",
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "is_negated": False,
    }

    res = verifier.verify(claim, hits)
    sent_text = captured["payload"]["hits"][0]["text"]
    assert len(sent_text) <= verifier.MAX_HIT_TEXT_CHARS
    assert "09 21CS55 15.12.2026 3rd sem postponed to 15.12.2026" in sent_text
    assert res["result"] == "supports"


def test_cached_client_is_evicted_on_connection_error_for_recovery(monkeypatch):
    created = []

    class _FlakyRealClient:
        def __init__(self, host=None, timeout=None):
            created.append((host, timeout))
            self.call_idx = len(created)

        def chat(self, **kwargs):
            if self.call_idx == 1:
                raise httpx.ConnectError("stale socket reset")
            return SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))

    llm._CLIENT_CACHE.clear()
    try:
        monkeypatch.setattr(llm, "_REAL_OLLAMA_CLIENT_CLS", _FlakyRealClient)
        monkeypatch.setattr(ollama, "Client", _FlakyRealClient)
        monkeypatch.setattr(llm, "_fast_connect_url", lambda url: url)

        with pytest.raises(LLMConnectionError):
            llm.chat_json("First call", base_url="http://localhost:11434", timeout=10.0)

        assert llm.chat_json("Recovery call", base_url="http://localhost:11434", timeout=10.0) == {"ok": True}
        assert len(created) == 2
    finally:
        llm._CLIENT_CACHE.clear()


@pytest.mark.parametrize(
    "case_name, claim_override, tail_phrase",
    [
        (
            "supporting_after_450",
            {"new_date": "2026-12-15"},
            "3rd sem exams are postponed to 15.12.2026 under VTU/Exam/QPDS/CW(1)/2026-2027/870",
        ),
        (
            "contradicting_after_450",
            {"new_date": "2026-12-25"},
            "3rd sem exams are postponed to 15.12.2026 only not December 25",
        ),
        (
            "negation_after_450",
            {"new_date": "2026-12-15"},
            "3rd sem exams are NOT postponed and remain unchanged as per official notice",
        ),
        (
            "postponed_date_after_450",
            {"event": "postponement", "exam": "3rd sem", "new_date": "2026-12-15"},
            "revised postponed examination date is 15.12.2026",
        ),
    ],
)
def test_compact_hit_text_preserves_single_line_ocr_evidence_after_450(
    case_name, claim_override, tail_phrase
):
    header = "VTU BELAGAVI CIRCULAR VTU/Exam/QPDS/CW(1)/2026-2027/870 "
    filler = "affiliated college instruction block without delimiters " * 14
    assert len(header) + len(filler) > 550
    single_line_ocr = f"{header}{filler}{tail_phrase}"
    assert "\n" not in single_line_ocr
    assert "." not in single_line_ocr.replace("15.12.2026", "")

    claim = {
        "event": "postponement",
        "exam": "3rd sem",
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        **claim_override,
    }
    compacted = verifier._compact_hit_text(single_line_ocr, claim)
    assert len(compacted) <= verifier.MAX_HIT_TEXT_CHARS
    assert "VTU BELAGAVI CIRCULAR" in compacted
    assert tail_phrase in compacted


def run_live_ollama_evaluation() -> list[dict]:
    """
    Repeatable live Ollama evaluation (unmocked) across 11 representative P3 cases.
    Run directly: python tests/test_p3_claims_verifier.py
    """
    import time as _time

    configured_model = llm._resolve_model(None)
    raw_calls: list[dict] = []
    orig_chat = ollama.Client.chat

    def _spy_chat(self, *args, **kwargs):
        resp = orig_chat(self, *args, **kwargs)
        raw_text = getattr(getattr(resp, "message", None), "content", None)
        if raw_text is None and isinstance(resp, dict):
            raw_text = resp.get("message", {}).get("content")
        raw_calls.append({"raw": raw_text})
        return resp

    ollama.Client.chat = _spy_chat
    try:
        official_hit = [
            {
                "text": (
                    "VISVESVARAYA TECHNOLOGICAL UNIVERSITY, BELAGAVI. "
                    "Circular No. VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026. "
                    "Sub: Revised Time Table for 3rd Semester B.E. Examinations. "
                    "Examinations originally scheduled for 22.08.2026 are postponed to 15.12.2026."
                ),
                "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
                "date": "2026-08-22",
                "file": "2026-08_timetable_02.pdf",
                "page": 1,
                "score": 0.95,
            }
        ]
        cases = [
            {
                "name": "clearly_supporting",
                "notice": (
                    "VTU Notification: 3rd sem exams under VTU/Exam/QPDS/CW(1)/2026-2027/870 "
                    "originally scheduled for 22.08.2026 are postponed to 15.12.2026."
                ),
                "expected_result": "supports",
            },
            {
                "name": "clearly_contradicting",
                "notice": (
                    "VTU Notification: 3rd sem exams under VTU/Exam/QPDS/CW(1)/2026-2027/870 "
                    "are postponed to 25.12.2026."
                ),
                "expected_result": "contradicts",
            },
            {
                "name": "unrelated_notice",
                "notice": (
                    "Anna University announces semester tuition fee refund applications "
                    "through the student finance portal."
                ),
                "expected_result": "not_found",
            },
            {
                "name": "original_vs_revised_date",
                "notice": (
                    "VTU Notification: 3rd sem exams under VTU/Exam/QPDS/CW(1)/2026-2027/870 "
                    "will be held on 22.08.2026."
                ),
                "expected_result": "contradicts",
            },
            {
                "name": "negated_claim",
                "notice": (
                    "VTU Circular No. VTU/Exam/QPDS/CW(1)/2026-2027/870: "
                    "3rd sem exams are NOT postponed to 15.12.2026."
                ),
                "expected_result": "not_found",
            },
            {
                "name": "matching_revised_date",
                "notice": (
                    "VTU Notification VTU/Exam/QPDS/CW(1)/2026-2027/870: "
                    "3rd sem exams postponed to 15.12.2026."
                ),
                "expected_result": "supports",
            },
            {
                "name": "conflicting_revised_date",
                "notice": (
                    "VTU Notification VTU/Exam/QPDS/CW(1)/2026-2027/870: "
                    "3rd sem exams postponed to 18.12.2026."
                ),
                "expected_result": "contradicts",
            },
            {
                "name": "original_date_only",
                "notice": (
                    "VTU Notification VTU/Exam/QPDS/CW(1)/2026-2027/870: "
                    "3rd sem exams scheduled for 22.08.2026."
                ),
                "expected_result": ("contradicts", "not_found"),
            },
            {
                "name": "unrelated_examination",
                "notice": (
                    "VTU Notification: 7th sem MBA exams postponed to 15.12.2026."
                ),
                "expected_result": "not_found",
            },
            {
                "name": "explicit_cancellation",
                "notice": (
                    "VTU Notification VTU/Exam/QPDS/CW(1)/2026-2027/870: "
                    "3rd sem exams are cancelled."
                ),
                "expected_result": "contradicts",
            },
            {
                "name": "unclear_or_missing_date",
                "notice": (
                    "VTU Notification: 3rd sem exams postponed until further notice."
                ),
                "expected_result": "not_found",
            },
        ]

        results = []
        print(f"=== LIVE P3 EVALUATION (model={configured_model}) ===")
        for item in cases:
            raw_calls.clear()
            t0 = _time.perf_counter()
            claim = claim_extractor.extract_claim(item["notice"])
            ver = verifier.verify(claim, official_hit)
            elapsed = _time.perf_counter() - t0
            exp = item["expected_result"]
            passed = (
                ver.get("result") in exp
                if isinstance(exp, tuple)
                else ver.get("result") == exp
            )
            row = {
                "case": item["name"],
                "expected": exp,
                "actual": ver.get("result"),
                "passed": passed,
                "llm_calls": len(raw_calls),
                "elapsed_s": round(elapsed, 2),
                "claim": claim,
                "raw_replies": [c["raw"] for c in raw_calls],
                "clause": ver.get("clause"),
            }
            results.append(row)
            print(
                f"- {row['case']}: expected={row['expected']} actual={row['actual']} "
                f"match={row['passed']} llm_calls={row['llm_calls']} ({row['elapsed_s']:.2f}s)"
            )
            print(f"  claim={row['claim']}")
            print(f"  raw_replies={row['raw_replies']}")
        passed_count = sum(1 for r in results if r["passed"])
        print(f"TOTAL_LIVE_MATCH: {passed_count}/{len(results)} (model={configured_model})")
        return results
    finally:
        ollama.Client.chat = orig_chat


if __name__ == "__main__":
    run_live_ollama_evaluation()


# ---------------------------------------------------------------------------
# Deterministic verifier safety checks (date, exam, issuer, event, missing)
# ---------------------------------------------------------------------------


def test_verifier_deterministic_guards_reject_false_supports(monkeypatch):
    official_hit = [
        {
            "text": (
                "VISVESVARAYA TECHNOLOGICAL UNIVERSITY, BELAGAVI. "
                "Circular No. VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026. "
                "Sub: Revised Time Table for 3rd Semester B.E. Examinations. "
                "Examinations originally scheduled for 22.08.2026 are postponed to 15.12.2026."
            ),
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "date": "2026-08-22",
            "file": "2026-08_timetable_02.pdf",
            "page": 1,
            "score": 0.95,
        }
    ]

    # Even if an LLM would return supports, these cases must block false supports without calling LLM.
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: pytest.fail("Deterministic safety guard should block before LLM call"),
    )

    # 1. Conflicting revised date -> contradicts
    r_date = verifier.verify(
        {
            "event": "postponement",
            "exam": "3rd sem",
            "new_date": "2026-12-25",
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "issuer": "VTU",
            "is_negated": False,
        },
        official_hit,
    )
    assert r_date["result"] == "contradicts"

    # 2. Original date mistaken as revised exam date -> contradicts
    r_old = verifier.verify(
        {
            "event": None,
            "exam": "3rd sem",
            "new_date": "2026-08-22",
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "issuer": "VTU",
            "is_negated": False,
        },
        official_hit,
    )
    assert r_old["result"] == "contradicts"

    # 3. Unrelated university issuer -> not_found
    r_issuer = verifier.verify(
        {"event": "application", "issuer": "Anna University", "is_negated": False},
        official_hit,
    )
    assert r_issuer["result"] == "not_found"

    # 4. Unrelated examination / stream -> not_found
    r_exam = verifier.verify(
        {
            "event": "postponement",
            "exam": "7th sem MBA",
            "new_date": "2026-12-15",
            "issuer": "VTU",
            "is_negated": False,
        },
        official_hit,
    )
    assert r_exam["result"] == "not_found"

    # 5. Explicit cancellation vs postponement hit on same circular -> contradicts
    r_cancel = verifier.verify(
        {
            "event": "cancellation",
            "exam": "3rd sem",
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "issuer": "VTU",
            "is_negated": False,
        },
        official_hit,
    )
    assert r_cancel["result"] == "contradicts"

    # 6. Missing revised date and missing circular on postponement -> not_found
    r_missing = verifier.verify(
        {
            "event": "postponement",
            "exam": "3rd sem",
            "new_date": None,
            "circular_no": None,
            "issuer": "VTU",
            "is_negated": False,
        },
        official_hit,
    )
    assert r_missing["result"] == "not_found"


def test_verifier_post_llm_guard_rejects_hallucinated_supports_on_event_or_circular_mismatch(
    monkeypatch,
):
    official_hit = [
        {
            "text": "VTU/Exam/QPDS/CW(1)/2026-2027/870: 3rd sem exams postponed to 15.12.2026.",
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "date": "2026-08-22",
            "file": "2026-08_timetable_02.pdf",
            "page": 1,
        }
    ]
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "result": "supports",
            "hit_index": 0,
            "clause": "3rd sem exams postponed to 15.12.2026.",
        },
    )

    # Different circular_no + hallucinated LLM supports -> must downgrade to not_found
    res = verifier.verify(
        {
            "event": "postponement",
            "exam": "3rd sem",
            "new_date": "2026-12-15",
            "circular_no": "VTU/EXAM/2026/999",
            "is_negated": False,
        },
        official_hit,
    )
    assert res["result"] == "not_found"


# ---------------------------------------------------------------------------
# Comprehensive correctness & alignment regression suite
# ---------------------------------------------------------------------------


def test_date_classification_distinguishes_revised_old_deadlines_commencement_and_publication(
    monkeypatch,
):
    # A. Originally scheduled vs postponed revised date
    msg_a = "Examinations originally scheduled for 22.08.2026 are postponed to 15.12.2026."
    claim_a = claim_extractor.extract_claim(msg_a)
    assert claim_a["new_date"] == "2026-12-15"
    assert claim_a["notice_date"] is None

    # Mixed notice in claim_extractor: revaluation deadline must not override postponement date
    mixed_msg = (
        "VTU Circular VTU/EXAM/2026/125: 3rd semester revaluation application last date is 10.12.2026; "
        "3rd semester exams are postponed to 15.12.2026."
    )
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: {
            "event": "postponement",
            "exam": "3rd semester",
            "new_date": "2026-12-15",
            "circular_no": "VTU/EXAM/2026/125",
            "issuer": "VTU",
            "notice_date": None,
        },
    )
    claim_mixed = claim_extractor.extract_claim(mixed_msg)
    assert claim_mixed["event"] == "postponement"
    assert claim_mixed["new_date"] == "2026-12-15"

    # B. Fee, revaluation, and hall-ticket deadlines must not populate revised_exam_dates
    for deadline_text, exp_iso in [
        ("3rd semester revaluation application last date is 10.12.2026.", "2026-12-10"),
        ("Last date for fee payment is extended to 11.12.2026.", "2026-12-11"),
        ("Hall ticket submission deadline is 12.12.2026.", "2026-12-12"),
    ]:
        dates = verifier._extract_hit_dates({"text": deadline_text})
        assert dates["revised_exam_dates"] == set()
        assert exp_iso in dates["deadline_dates"]

    # Revaluation deadline hit must neither contradict nor falsely support a postponement claim
    reval_hit = [
        {
            "text": "VTU Notification: 3rd semester revaluation application last date is 10.12.2026.",
            "circular_no": "VTU/REV/2026/90",
            "date": "2026-12-01",
            "file": "reval.pdf",
            "page": 1,
        }
    ]
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": "3rd semester revaluation application last date is 10.12.2026.",
        },
    )
    assert (
        verifier.verify(
            {
                "event": "postponement",
                "exam": "3rd semester",
                "new_date": "2026-12-15",
                "issuer": "VTU",
                "is_negated": False,
            },
            reval_hit,
        )["result"]
        == "not_found"
    )

    # C. Timetable commencing from a date must not extract as postponement or support postponement
    tt_msg = "Time Table for 3rd semester examinations commencing from 15.12.2026."
    tt_claim = claim_extractor.extract_claim(tt_msg)
    assert tt_claim["event"] == "timetable"
    tt_dates = verifier._extract_hit_dates({"text": tt_msg})
    assert tt_dates["revised_exam_dates"] == set()
    assert "2026-12-15" in tt_dates["commencement_dates"]

    tt_hit = [
        {
            "text": tt_msg,
            "circular_no": "VTU/TT/2026/12",
            "date": "2026-11-25",
            "file": "tt.pdf",
            "page": 1,
        }
    ]
    assert (
        verifier.verify(
            {
                "event": "postponement",
                "exam": "3rd semester",
                "new_date": "2026-12-15",
                "circular_no": "VTU/TT/2026/12",
                "issuer": "VTU",
                "is_negated": False,
            },
            tt_hit,
        )["result"]
        == "not_found"
    )

    # D. Publication date under review must never support or contradict a concrete postponed date
    review_hit = [
        {
            "text": "Circular dated 15.12.2026: 3rd semester postponement request is under review.",
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "date": "2026-12-15",
            "file": "review.pdf",
            "page": 1,
        }
    ]
    review_dates = verifier._extract_hit_dates(review_hit[0])
    assert review_dates["revised_exam_dates"] == set()
    assert "2026-12-15" in review_dates["publication_dates"]
    assert (
        verifier.verify(
            {
                "event": "postponement",
                "exam": "3rd semester",
                "new_date": "2026-12-15",
                "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
                "issuer": "VTU",
                "is_negated": False,
            },
            review_hit,
        )["result"]
        == "not_found"
    )


def test_continuation_and_cancellation_clauses_respect_exam_scope(monkeypatch):
    def _mock_support(*a, **kw):
        return {
            "result": "supports",
            "hit_index": 0,
            "clause": "3rd semester examinations are postponed to 15.12.2026.",
        }

    monkeypatch.setattr(verifier, "chat_json", _mock_support)
    claim_3rd_postpone = {
        "event": "postponement",
        "exam": "3rd semester",
        "new_date": "2026-12-15",
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "issuer": "VTU",
        "is_negated": False,
    }

    # 1. Other semesters remain unchanged -> must support 3rd semester postponement
    hit_other_sem = [
        {
            "text": (
                "VTU/Exam/QPDS/CW(1)/2026-2027/870: "
                "3rd semester examinations are postponed to 15.12.2026. "
                "All other semester examinations remain unchanged."
            ),
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "file": "qpds_870.pdf",
            "page": 1,
        }
    ]
    assert verifier.verify(claim_3rd_postpone, hit_other_sem)["result"] == "supports"

    # 2. Other examinations held as scheduled / timings unchanged -> still supports 3rd sem
    hit_other_exam = [
        {
            "text": (
                "VTU/Exam/QPDS/CW(1)/2026-2027/870: "
                "3rd semester examinations are postponed to 15.12.2026. "
                "Other examinations will be held as scheduled. Practical timings remain unchanged."
            ),
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "file": "qpds_870.pdf",
            "page": 1,
        }
    ]
    assert verifier.verify(claim_3rd_postpone, hit_other_exam)["result"] == "supports"

    # 3. Cancellation and postponement in different clauses:
    hit_mixed_events = [
        {
            "text": (
                "VTU/Exam/QPDS/CW(1)/2026-2027/870: "
                "1st semester examinations are cancelled. "
                "3rd semester examinations are postponed to 15.12.2026."
            ),
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "file": "qpds_870.pdf",
            "page": 1,
        }
    ]
    assert verifier.verify(claim_3rd_postpone, hit_mixed_events)["result"] == "supports"
    assert (
        verifier.verify(
            {
                "event": "postponement",
                "exam": "1st semester",
                "new_date": "2026-12-15",
                "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
                "issuer": "VTU",
                "is_negated": False,
            },
            hit_mixed_events,
        )["result"]
        == "contradicts"
    )

    # 4. Cancellation vs postponement in BOTH directions
    assert (
        verifier.verify(
            {
                "event": "cancellation",
                "exam": "3rd semester",
                "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
                "issuer": "VTU",
                "is_negated": False,
            },
            hit_other_sem,
        )["result"]
        == "contradicts"
    )
    hit_cancelled_3rd = [
        {
            "text": "VTU/Exam/QPDS/CW(1)/2026-2027/870: 3rd semester examinations are cancelled.",
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "file": "qpds_870.pdf",
            "page": 1,
        }
    ]
    assert verifier.verify(claim_3rd_postpone, hit_cancelled_3rd)["result"] == "contradicts"

    # 5. Ambiguous continuation wording must stay not_found (neither contradicts nor supports)
    hit_ambiguous_cont = [
        {
            "text": (
                "VTU/Exam/QPDS/CW(1)/2026-2027/870: "
                "3rd semester examinations may continue as scheduled subject to approval."
            ),
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "file": "qpds_870.pdf",
            "page": 1,
        }
    ]
    assert verifier.verify(claim_3rd_postpone, hit_ambiguous_cont)["result"] == "not_found"


def test_university_and_exam_stream_alignment_handles_generic_and_variants(monkeypatch):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "result": "supports",
            "hit_index": 0,
            "clause": "Circular by the University: III semester exams postponed to 15.12.2026.",
        },
    )

    # Generic "the University" / "this University" must not conflict with VTU
    generic_uni_hit = [
        {
            "text": (
                "Circular by the University: Students of this University are informed that "
                "III semester exams are postponed to 15.12.2026."
            ),
            "circular_no": "2026-2027/870",
            "file": "notice.pdf",
            "page": 1,
        }
    ]
    res_roman = verifier.verify(
        {
            "event": "postponement",
            "exam": "3rd semester",
            "new_date": "2026-12-15",
            "issuer": "VTU",
            "is_negated": False,
        },
        generic_uni_hit,
    )
    assert res_roman["result"] == "supports"

    # Full Visvesvaraya Technological University claim vs abbreviated VTU hit
    vtu_abbr_hit = [
        {
            "text": "VTU Circular 870: 3rd sem B.E. exams postponed to 15.12.2026.",
            "circular_no": "870",
            "file": "vtu.pdf",
            "page": 1,
        }
    ]
    assert (
        verifier.verify(
            {
                "event": "postponement",
                "exam": "3rd sem",
                "new_date": "2026-12-15",
                "issuer": "Visvesvaraya Technological University",
                "is_negated": False,
            },
            vtu_abbr_hit,
        )["result"]
        == "supports"
    )

    # Explicit non-VTU university -> not_found
    anna_hit = [
        {
            "text": "Anna University: 3rd sem B.E. exams postponed to 15.12.2026.",
            "circular_no": "870",
            "file": "anna.pdf",
            "page": 1,
        }
    ]
    assert (
        verifier.verify(
            {
                "event": "postponement",
                "exam": "3rd sem",
                "new_date": "2026-12-15",
                "issuer": "VTU",
                "is_negated": False,
            },
            anna_hit,
        )["result"]
        == "not_found"
    )

    # III semester vs 4th semester -> not_found
    assert verifier._exams_conflict("III semester", "4th semester examinations") is True
    assert verifier._exams_conflict("III semester", "3rd semester examinations") is False

    # Degree/mode/branch/scheme mismatches must not equate, while missing info stays allowed
    assert verifier._exams_conflict("3rd sem B.E.", "3rd sem B.Arch examinations") is True
    assert verifier._exams_conflict("3rd sem MBA", "3rd sem MCA examinations") is True
    assert verifier._exams_conflict("3rd sem practical", "3rd sem theory examinations") is True
    assert verifier._exams_conflict("3rd sem Mechanical", "3rd sem Civil examinations") is True
    assert verifier._exams_conflict("3rd sem 2018 scheme", "3rd sem 2022 scheme") is True
    assert verifier._exams_conflict("3rd sem B.E.", "3rd sem examinations") is False
    assert verifier._issuer_conflicts(None, anna_hit[0]) is False


def test_missing_circular_number_requires_aligned_stream_and_session(monkeypatch):
    # Even if LLM says supports or contradicts, misaligned stream/session without circular must stay not_found
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "contradicts",
            "hit_index": 0,
            "clause": "3rd sem B.Arch exams postponed to 10.12.2026.",
        },
    )
    barch_hit = [
        {
            "text": "VTU/EXAM/2026/55: 3rd sem B.Arch exams postponed to 10.12.2026.",
            "circular_no": "VTU/EXAM/2026/55",
            "date": "2026-08-22",
            "file": "barch.pdf",
            "page": 1,
        }
    ]
    # Generic 3rd sem claim with missing circular_no against specialized B.Arch circular -> not_found
    assert (
        verifier.verify(
            {
                "event": "postponement",
                "exam": "3rd sem",
                "new_date": "2026-12-15",
                "circular_no": None,
                "issuer": "VTU",
                "is_negated": False,
            },
            barch_hit,
        )["result"]
        == "not_found"
    )

    # Older examination session (2025 hit vs 2026 claim without circular_no) -> not_found
    older_session_hit = [
        {
            "text": "VTU/EXAM/2025/870 dated 22.08.2025: 3rd sem B.E. exams postponed to 15.12.2025.",
            "circular_no": "VTU/EXAM/2025/870",
            "date": "2025-08-22",
            "file": "old_2025.pdf",
            "page": 1,
        }
    ]
    assert (
        verifier.verify(
            {
                "event": "postponement",
                "exam": "3rd sem",
                "new_date": "2026-12-15",
                "circular_no": None,
                "issuer": "VTU",
                "is_negated": False,
            },
            older_session_hit,
        )["result"]
        == "not_found"
    )

    # Missing circular_no + incomplete evidence -> not_found
    incomplete_hit = [
        {
            "text": "VTU/EXAM/2026/91: Revised dates for 3rd sem will be announced soon.",
            "circular_no": "VTU/EXAM/2026/91",
            "file": "incomplete.pdf",
            "page": 1,
        }
    ]
    assert (
        verifier.verify(
            {
                "event": "postponement",
                "exam": "3rd sem",
                "new_date": "2026-12-15",
                "circular_no": None,
                "issuer": "VTU",
                "is_negated": False,
            },
            incomplete_hit,
        )["result"]
        == "not_found"
    )

    # Missing circular_no WITH aligned exam + same session + matching revised date -> supports
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": "3rd sem B.E. exams postponed to 15.12.2026.",
        },
    )
    aligned_hit = [
        {
            "text": "VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026: 3rd sem B.E. exams postponed to 15.12.2026.",
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "date": "2026-08-22",
            "file": "qpds_870.pdf",
            "page": 1,
        }
    ]
    assert (
        verifier.verify(
            {
                "event": "postponement",
                "exam": "3rd sem",
                "new_date": "2026-12-15",
                "circular_no": None,
                "issuer": "VTU",
                "is_negated": False,
            },
            aligned_hit,
        )["result"]
        == "supports"
    )


def test_publication_date_metadata_and_find_best_clause(monkeypatch):
    # Metadata date differing from notice_date WITHOUT explicit printed issue date must NOT contradict
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": "3rd sem exams postponed to 15.12.2026.",
        },
    )
    ambiguous_meta_hit = [
        {
            "text": "VTU/Exam/QPDS/CW(1)/2026-2027/870: 3rd sem exams postponed to 15.12.2026.",
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "date": "2026-09-01",
            "file": "qpds_870.pdf",
            "page": 1,
        }
    ]
    res_meta = verifier.verify(
        {
            "event": "postponement",
            "exam": "3rd sem",
            "new_date": "2026-12-15",
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "issuer": "VTU",
            "notice_date": "2026-08-22",
            "is_negated": False,
        },
        ambiguous_meta_hit,
    )
    assert res_meta["result"] == "supports"

    # Explicit printed Circular dated in text contradicting claim notice_date returns publication clause, not event clause
    explicit_pub_hit = [
        {
            "text": (
                "Circular No. VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026. "
                "3rd sem exams postponed to 15.12.2026."
            ),
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "date": "2026-08-22",
            "file": "qpds_870.pdf",
            "page": 1,
        }
    ]
    res_pub = verifier.verify(
        {
            "event": "postponement",
            "exam": "3rd sem",
            "new_date": "2026-12-15",
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "issuer": "VTU",
            "notice_date": "2026-08-10",
            "is_negated": False,
        },
        explicit_pub_hit,
    )
    assert res_pub["result"] == "contradicts"
    assert "22.08.2026" in res_pub["clause"]

    # _find_best_clause with strict_target=True must return None when date is missing from text
    assert (
        verifier._find_best_clause(
            "3rd sem exams postponed to 15.12.2026.",
            target_iso="2026-09-01",
            strict_target=True,
        )
        is None
    )


def test_post_llm_validator_blocks_ungrounded_contradicts_and_empty_revised_supports(
    monkeypatch,
):
    # Hit 0 is aligned ambiguity; Hit 1 is unrelated university/exam.
    # Mock LLM picks "contradicts" on unrelated hit 1 -> must be rejected to not_found.
    hits = [
        {
            "text": "VTU Notice: 3rd sem examination details will be announced later.",
            "circular_no": "VTU/EXAM/2026/01",
            "file": "vtu_01.pdf",
            "page": 1,
        },
        {
            "text": "Anna University announces tuition fee payment schedule.",
            "circular_no": "AU/FIN/2026/99",
            "file": "au_fee.pdf",
            "page": 1,
        },
    ]
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "contradicts",
            "hit_index": 1,
            "clause": "Anna University announces tuition fee payment schedule.",
        },
    )
    res_unrel = verifier.verify(
        {
            "event": "postponement",
            "exam": "3rd sem",
            "new_date": "2026-12-15",
            "issuer": "VTU",
            "is_negated": False,
        },
        hits,
    )
    assert res_unrel["result"] == "not_found"

    # Empty revised_exam_dates + mocked LLM "contradicts" on ambiguous hit -> must stay not_found
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "contradicts",
            "hit_index": 0,
            "clause": "postponement request is under review.",
        },
    )
    res_ambig = verifier.verify(
        {
            "event": "postponement",
            "exam": "3rd sem",
            "new_date": "2026-12-15",
            "circular_no": "VTU/EXAM/2026/01",
            "issuer": "VTU",
            "is_negated": False,
        },
        [
            {
                "text": "VTU/EXAM/2026/01 dated 15.12.2026: 3rd sem postponement request is under review.",
                "circular_no": "VTU/EXAM/2026/01",
                "file": "vtu_01.pdf",
                "page": 1,
            }
        ],
    )
    assert res_ambig["result"] == "not_found"


def test_verify_preserves_late_non_regex_contradiction_after_450_end_to_end(monkeypatch):
    late_clause = (
        "3rd semester examination postponement proposal was rejected by the Academic Senate."
    )
    filler = "VTU 2026 general examination centre instruction manual block. " * 11
    assert len(filler) > 550
    long_text = f"VTU/EXAM/2026/77 Notification. {filler}{late_clause}"

    captured = {}

    def fake_chat_json(prompt, system_prompt=None):
        captured["prompt"] = prompt
        return {
            "result": "contradicts",
            "hit_index": 0,
            "clause": late_clause,
        }

    monkeypatch.setattr(verifier, "chat_json", fake_chat_json)

    res = verifier.verify(
        {
            "event": "postponement",
            "exam": "3rd semester",
            "new_date": "2026-12-15",
            "circular_no": "VTU/EXAM/2026/77",
            "issuer": "VTU",
            "is_negated": False,
        },
        [
            {
                "text": long_text,
                "circular_no": "VTU/EXAM/2026/77",
                "file": "senate_77.pdf",
                "page": 3,
            }
        ],
    )
    assert late_clause in captured["prompt"]
    assert res["result"] == "contradicts"
    assert res["clause"] == late_clause
    assert res["circular_no"] == "VTU/EXAM/2026/77"
    assert res["file"] == "senate_77.pdf"
    assert res["page"] == 3


def test_negated_claim_skips_verifier_llm_and_never_false_verifies(monkeypatch):
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: pytest.fail("Clear negated notice should not call extraction LLM"),
    )
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: pytest.fail("Verifier LLM must not be invoked for negated claim"),
    )

    claim = claim_extractor.extract_claim(
        "VTU/Exam/QPDS/CW(1)/2026-2027/870: 3rd sem exams are NOT postponed to 15.12.2026."
    )
    assert claim["is_negated"] is True
    assert claim["new_date"] is None
    assert claim["event"] == "no postponement"
    res = verifier.verify(
        claim,
        [
            {
                "text": "VTU/Exam/QPDS/CW(1)/2026-2027/870: 3rd sem exams postponed to 15.12.2026.",
                "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
                "file": "qpds_870.pdf",
                "page": 1,
            }
        ],
    )
    assert res["result"] == "not_found"


@pytest.mark.parametrize(
    "hit_text",
    [
        "VTU/EXAM/2026/55: 3rd semester B.Arch examinations are postponed to 15.12.2026.",
        "VTU/EXAM/2026/55: 3rd semester MBA examinations are postponed to 15.12.2026.",
        "VTU/EXAM/2026/55: 3rd semester revaluation examinations are postponed to 15.12.2026.",
        "VTU/EXAM/2026/55: 3rd semester practical examinations are postponed to 15.12.2026.",
    ],
)
def test_specialized_evidence_does_not_support_generic_semester_claim(monkeypatch, hit_text):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": hit_text,
        },
    )
    generic_claim = {
        "event": "postponement",
        "exam": "3rd semester",
        "new_date": "2026-12-15",
        "circular_no": "VTU/EXAM/2026/55",
        "issuer": "VTU",
        "is_negated": False,
    }
    res = verifier.verify(
        generic_claim,
        [
            {
                "text": hit_text,
                "circular_no": "VTU/EXAM/2026/55",
                "file": "spec.pdf",
                "page": 1,
            }
        ],
    )
    assert res["result"] == "not_found"


def test_generic_claim_supports_regular_be_and_explicit_specialized_claim(monkeypatch):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": "3rd Semester B.E. Examinations are postponed to 15.12.2026.",
        },
    )
    assert (
        verifier.verify(
            {
                "event": "postponement",
                "exam": "3rd semester",
                "new_date": "2026-12-15",
                "circular_no": "VTU/EXAM/2026/870",
                "issuer": "VTU",
                "is_negated": False,
            },
            [
                {
                    "text": "VTU/EXAM/2026/870: 3rd Semester B.E. Examinations are postponed to 15.12.2026.",
                    "circular_no": "VTU/EXAM/2026/870",
                    "file": "be_870.pdf",
                    "page": 1,
                }
            ],
        )["result"]
        == "supports"
    )

    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": "3rd semester B.Arch examinations are postponed to 15.12.2026.",
        },
    )
    assert (
        verifier.verify(
            {
                "event": "postponement",
                "exam": "3rd semester B.Arch",
                "new_date": "2026-12-15",
                "circular_no": "VTU/EXAM/2026/55",
                "issuer": "VTU",
                "is_negated": False,
            },
            [
                {
                    "text": "VTU/EXAM/2026/55: 3rd semester B.Arch examinations are postponed to 15.12.2026.",
                    "circular_no": "VTU/EXAM/2026/55",
                    "file": "barch_55.pdf",
                    "page": 1,
                }
            ],
        )["result"]
        == "supports"
    )


@pytest.mark.parametrize(
    "hit_text, claim_override, clause",
    [
        (
            "VTU/EXAM/2026/77: The 3rd semester postponement request was turned down by the Vice Chancellor.",
            {},
            "The 3rd semester postponement request was turned down by the Vice Chancellor.",
        ),
        (
            "VTU/EXAM/2026/77: Earlier 3rd semester examination dates of 22.08.2026 are explicitly retained.",
            {},
            "Earlier 3rd semester examination dates of 22.08.2026 are explicitly retained.",
        ),
        (
            "VTU/EXAM/2026/77: Proposal for 3rd semester examination postponement was not approved.",
            {},
            "Proposal for 3rd semester examination postponement was not approved.",
        ),
        (
            "VTU/EXAM/2026/77: Only 3rd semester students with 75% attendance are eligible for examinations.",
            {"event": "eligibility exemption", "new_date": None},
            "Only 3rd semester students with 75% attendance are eligible for examinations.",
        ),
    ],
)
def test_semantic_contradictions_grounded_without_regex_only_relies(
    monkeypatch, hit_text, claim_override, clause
):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "contradicts",
            "hit_index": 0,
            "clause": clause,
        },
    )
    claim = {
        "event": "postponement",
        "exam": "3rd semester",
        "new_date": "2026-12-15",
        "circular_no": "VTU/EXAM/2026/77",
        "issuer": "VTU",
        "is_negated": False,
        **claim_override,
    }
    res = verifier.verify(
        claim,
        [
            {
                "text": hit_text,
                "circular_no": "VTU/EXAM/2026/77",
                "file": "authority.pdf",
                "page": 1,
            }
        ],
    )
    assert res["result"] == "contradicts"
    assert res["clause"] == clause


def test_conflicting_clauses_in_same_circular_never_falsely_support(monkeypatch):
    # Even if LLM says supports on clause 0, conflicting withdrawal/second date in same circular must block SUPPORTS
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": "3rd semester examinations postponed to 15.12.2026.",
        },
    )
    claim = {
        "event": "postponement",
        "exam": "3rd semester",
        "new_date": "2026-12-15",
        "circular_no": "VTU/EXAM/2026/870",
        "issuer": "VTU",
        "is_negated": False,
    }

    # Withdrawal after postponement clause -> contradicts
    withdrawn_hit = [
        {
            "text": (
                "VTU/EXAM/2026/870: 3rd semester examinations postponed to 15.12.2026. "
                "Corrigendum: 3rd semester postponement is withdrawn."
            ),
            "circular_no": "VTU/EXAM/2026/870",
            "file": "corr.pdf",
            "page": 1,
        }
    ]
    assert verifier.verify(claim, withdrawn_hit)["result"] == "contradicts"

    # Two conflicting revised dates for the exact same exam -> not_found (never supports!)
    dual_date_hit = [
        {
            "text": (
                "VTU/EXAM/2026/870: 3rd semester examinations postponed to 15.12.2026; "
                "3rd semester examinations rescheduled to 20.12.2026."
            ),
            "circular_no": "VTU/EXAM/2026/870",
            "file": "dual.pdf",
            "page": 1,
        }
    ]
    assert verifier.verify(claim, dual_date_hit)["result"] == "not_found"


def test_non_exam_holiday_notice_cannot_support_postponement(monkeypatch):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": "Holiday declared for 3rd semester campus festival.",
        },
    )
    res = verifier.verify(
        {
            "event": "postponement",
            "exam": "3rd semester",
            "circular_no": "VTU/EXAM/2026/10",
            "issuer": "VTU",
            "is_negated": False,
        },
        [
            {
                "text": "VTU/EXAM/2026/10: Holiday declared for 3rd semester campus festival.",
                "circular_no": "VTU/EXAM/2026/10",
                "file": "holiday.pdf",
                "page": 1,
            }
        ],
    )
    assert res["result"] == "not_found"


def test_positive_event_with_negative_qualification_and_ambiguous_hedge(monkeypatch):
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: pytest.fail("Clear notice should extract deterministically without LLM"),
    )

    c_pos = claim_extractor.extract_claim(
        "3rd semester exams are postponed to 15.12.2026, not cancelled."
    )
    assert c_pos["event"] == "postponement"
    assert c_pos["exam"] == "3rd semester"
    assert c_pos["new_date"] == "2026-12-15"
    assert c_pos["is_negated"] is False

    c_pos_nodate = claim_extractor.extract_claim("Exams are postponed, not cancelled.")
    assert c_pos_nodate["event"] == "postponement"
    assert c_pos_nodate["is_negated"] is False
    assert c_pos_nodate["new_date"] is None

    for msg, expected_event in [
        ("Exams are not postponed.", "no postponement"),
        ("Exams have not been cancelled.", "not cancelled"),
        ("Rumours of postponement are false.", "false rumour"),
        ("Exams may be postponed but no decision has been taken.", "no decision"),
    ]:
        c_neg = claim_extractor.extract_claim(msg)
        assert c_neg["is_negated"] is True
        assert c_neg["event"] == expected_event
        assert c_neg["new_date"] is None
        assert (
            verifier.verify(
                c_neg,
                [
                    {
                        "text": "VTU: 3rd sem exams postponed to 15.12.2026.",
                        "circular_no": "VTU/EXAM/2026/870",
                        "file": "c870.pdf",
                        "page": 1,
                    }
                ],
            )["result"]
            == "not_found"
        )

    # Hedged without explicit decision denial ("may be postponed to <date>") must not confirm deterministically
    fallback_calls = []
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda prompt, system_prompt=None: (
            fallback_calls.append(prompt)
            or {
                "event": None,
                "exam": None,
                "new_date": None,
                "circular_no": None,
                "issuer": None,
                "notice_date": None,
            }
        ),
    )
    c_hedge = claim_extractor.extract_claim("Exams may be postponed to 15.12.2026.")
    assert len(fallback_calls) == 1
    assert c_hedge["event"] is None


def test_long_ocr_compaction_preserves_late_corrigendum_and_conflicting_clauses(
    monkeypatch,
):
    claim = {
        "event": "postponement",
        "exam": "3rd sem B.E.",
        "new_date": "2026-12-15",
        "circular_no": "VTU/EXAM/2026/870",
        "issuer": "VTU",
        "is_negated": False,
    }
    filler = "VTU 2026 general examination seating instruction handbook note. " * 10
    assert len(filler) > 550

    early_clause = (
        "3rd sem B.E. exams originally scheduled for 22.08.2026 are postponed to 15.12.2026."
    )
    late_corrigendum = (
        "Corrigendum VTU/EXAM/2026/870: 3rd sem B.E. postponement stands withdrawn."
    )
    long_conflicting_ocr = (
        f"VISVESVARAYA TECHNOLOGICAL UNIVERSITY CIRCULAR. {early_clause} {filler} {late_corrigendum}"
    )

    compacted = verifier._compact_hit_text(long_conflicting_ocr, claim)
    assert len(compacted) <= verifier.MAX_HIT_TEXT_CHARS
    assert "22.08.2026" in compacted
    assert "15.12.2026" in compacted
    assert "Corrigendum VTU/EXAM/2026/870" in compacted
    assert "withdrawn" in compacted

    # Full-text deterministic verification must inspect the late corrigendum even past 450 chars
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: pytest.fail("Conflicting late corrigendum should contradict deterministically"),
    )
    res_det = verifier.verify(
        claim,
        [
            {
                "text": long_conflicting_ocr,
                "circular_no": "VTU/EXAM/2026/870",
                "file": "corrigendum_870.pdf",
                "page": 1,
            }
        ],
    )
    assert res_det["result"] == "contradicts"
    assert "withdrawn" in res_det["clause"]

    # Non-regex late semantic contradiction at the very end of a long OCR document
    late_semantic = "3rd sem B.E. postponement proposal was turned down by the Academic Senate."
    long_semantic_ocr = f"VTU/EXAM/2026/870 Notice. {filler} {late_semantic}"
    captured = {}

    def fake_chat(prompt, system_prompt=None):
        captured["prompt"] = prompt
        return {"result": "contradicts", "hit_index": 0, "clause": late_semantic}

    monkeypatch.setattr(verifier, "chat_json", fake_chat)
    res_sem = verifier.verify(
        claim,
        [
            {
                "text": long_semantic_ocr,
                "circular_no": "VTU/EXAM/2026/870",
                "file": "senate_870.pdf",
                "page": 2,
            }
        ],
    )
    assert late_semantic in captured["prompt"]
    assert res_sem["result"] == "contradicts"
    assert res_sem["clause"] == late_semantic


def test_warmup_model_passes_matching_num_ctx(monkeypatch):
    calls = []

    class _CtxClient:
        def chat(self, **kwargs):
            calls.append(kwargs)
            return {}

    monkeypatch.setattr(ollama, "Client", lambda host=None, timeout=None: _CtxClient())
    assert llm.warmup_model(num_ctx=1024) is True
    assert calls[0]["options"] == {"num_ctx": 1024}


# ---------------------------------------------------------------------------
# Contrastive negation, long OCR edge cases, and full verdict audit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "message, expected_negated, expected_event, expected_date",
    [
        ("Exams postponed, not cancelled.", False, "postponement", None),
        ("Exams postponed, not withdrawn.", False, "postponement", None),
        ("Exams postponed, not revoked.", False, "postponement", None),
        ("Postponement confirmed, cancellation denied.", False, "postponement", None),
        ("Exams not postponed.", True, "no postponement", None),
        ("Postponement rumours are false.", True, "false rumour", None),
        ("Postponement denied.", True, "no postponement", None),
        ("Exams postponed, but the date is not confirmed.", True, "no decision", None),
        (
            "Exams postponed to 15.12.2026, but the date is not confirmed.",
            True,
            "no decision",
            None,
        ),
        (
            "3rd semester exams postponed to 15.12.2026, not withdrawn.",
            False,
            "postponement",
            "2026-12-15",
        ),
    ],
)
def test_contrastive_negation_variants_and_unconfirmed_date(
    monkeypatch, message, expected_negated, expected_event, expected_date
):
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: pytest.fail("Clear contrastive/denial case should extract deterministically"),
    )

    claim = claim_extractor.extract_claim(message)
    assert claim["is_negated"] is expected_negated
    assert claim["event"] == expected_event
    assert claim["new_date"] == expected_date


def test_long_ocr_compaction_edge_cases_and_incomplete_evidence_guard(monkeypatch):
    claim = {
        "event": "postponement",
        "exam": "3rd sem B.E.",
        "new_date": "2026-12-15",
        "circular_no": "VTU/EXAM/2026/870",
        "issuer": "VTU",
        "is_negated": False,
    }

    # 1. Long delimiter-free OCR (>600 chars) with late contradiction near the end
    filler_nodelim = "vtu belagavi examination centre manual instruction line without punctuation " * 10
    late_nodelim_contra = "Academic Senate turned down the 3rd sem B.E. postponement request"
    delim_free_ocr = f"VTU BELAGAVI {filler_nodelim}{late_nodelim_contra}"
    assert "." not in delim_free_ocr.replace("B.E.", "")
    comp_nodelim = verifier._compact_hit_text(delim_free_ocr, claim)
    assert len(comp_nodelim) <= verifier.MAX_HIT_TEXT_CHARS
    assert "turned down" in comp_nodelim

    # 2. Broken OCR punctuation + table transitions without periods
    table_ocr = (
        "VTU/EXAM/2026/870 Revised Time Table "
        "01 21CS31 scheduled on 22.08.2026 morning "
        "02 21CS32 scheduled on 22.08.2026 morning "
        "03 21CS33 scheduled on 22.08.2026 morning "
        "04 21CS34 scheduled on 22.08.2026 morning "
        "05 21CS35 scheduled on 22.08.2026 morning "
        "06 21CS36 scheduled on 22.08.2026 morning "
        "07 21CS37 3rd sem B.E. exams postponed to 15.12.2026"
    )
    comp_table = verifier._compact_hit_text(table_ocr, claim)
    assert len(comp_table) <= verifier.MAX_HIT_TEXT_CHARS
    assert "15.12.2026" in comp_table

    # 3. Important cue/extra-date evidence omitted from 450-char budget -> must NEVER return supports
    long_incomplete_text = (
        "VTU/EXAM/2026/870: 3rd sem B.E. exams postponed to 15.12.2026. "
        + " ".join(
            [
                f"However condition {i} except batch {i} applies without exemption on 2{i}.12.2026 for hall ticket."
                for i in range(1, 7)
            ]
        )
    )
    comp_inc, omitted = verifier._compact_hit_text_with_meta(long_incomplete_text, claim)
    assert len(comp_inc) <= verifier.MAX_HIT_TEXT_CHARS
    assert omitted is True

    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": "3rd sem B.E. exams postponed to 15.12.2026.",
        },
    )
    assert (
        verifier.verify(
            claim,
            [
                {
                    "text": long_incomplete_text,
                    "circular_no": "VTU/EXAM/2026/870",
                    "file": "long_inc.pdf",
                    "page": 1,
                }
            ],
        )["result"]
        == "not_found"
    )


def test_false_positive_and_false_negative_verdict_paths(monkeypatch):
    official_hit = [
        {
            "text": (
                "VISVESVARAYA TECHNOLOGICAL UNIVERSITY, BELAGAVI. "
                "Circular No. VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026. "
                "3rd sem B.E. examinations originally scheduled for 22.08.2026 are postponed to 15.12.2026."
            ),
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "date": "2026-08-22",
            "file": "2026-08_timetable_02.pdf",
            "page": 1,
            "score": 0.95,
        }
    ]
    monkeypatch.setattr(pipeline, "search", lambda q: official_hit)
    monkeypatch.setattr(
        pipeline,
        "known_numbers",
        lambda: {"vtu/exam/qpds/cw(1)/2026-2027/870"},
    )
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": "3rd sem B.E. examinations originally scheduled for 22.08.2026 are postponed to 15.12.2026.",
        },
    )

    # Genuine positive with contrastive negation must verify (no false negative!)
    res_verified = pipeline.verify_notice(
        "VTU Circular VTU/Exam/QPDS/CW(1)/2026-2027/870: "
        "3rd sem exams postponed to 15.12.2026, not withdrawn."
    )
    assert res_verified["claim"]["is_negated"] is False
    assert res_verified["evidence"]["result"] == "supports"
    assert res_verified["verdict"] == "Verified"

    # Original date claimed as revised date -> Contradicted
    res_contra = pipeline.verify_notice(
        "VTU Circular VTU/Exam/QPDS/CW(1)/2026-2027/870: "
        "3rd sem exams postponed to 22.08.2026."
    )
    assert res_contra["evidence"]["result"] == "contradicts"
    assert res_contra["verdict"] == "Contradicted"

    # Unconfirmed date -> Unverified / not_found (no false positive!)
    res_unconf = pipeline.verify_notice(
        "VTU Circular VTU/Exam/QPDS/CW(1)/2026-2027/870: "
        "3rd sem exams postponed, but the date is not confirmed."
    )
    assert res_unconf["evidence"]["result"] == "not_found"
    assert res_unconf["verdict"] == "Unverified"

    # Unrelated circular number despite matching text -> not_found / Unverified
    res_unrel_circ = pipeline.verify_notice(
        "VTU Circular VTU/EXAM/2026/999: 3rd sem exams postponed to 15.12.2026."
    )
    assert res_unrel_circ["evidence"]["result"] == "not_found"
    assert res_unrel_circ["verdict"] == "Unverified"


def test_confirmed_postponement_without_date_requires_circular_or_exam_grounding(
    monkeypatch,
):
    official_hit = [
        {
            "text": (
                "VTU Circular No. VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026: "
                "3rd sem B.E. examinations are postponed to 15.12.2026."
            ),
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "date": "2026-08-22",
            "file": "qpds_870.pdf",
            "page": 1,
        }
    ]
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: pytest.fail("Should extract deterministically"),
    )
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": "3rd sem B.E. examinations are postponed to 15.12.2026.",
        },
    )

    # 1. Bare undated claim without circular/exam/date -> stays not_found (never invents scope/date)
    bare_claim = claim_extractor.extract_claim("Postponement confirmed, cancellation denied.")
    assert bare_claim["is_negated"] is False
    assert bare_claim["event"] == "postponement"
    assert bare_claim["new_date"] is None
    assert verifier.verify(bare_claim, official_hit)["result"] == "not_found"

    # 2. Same phrasing grounded to explicit circular_no -> supports when postponed, contradicts when cancelled
    grounded_claim = claim_extractor.extract_claim(
        "VTU Circular VTU/Exam/QPDS/CW(1)/2026-2027/870: "
        "3rd sem postponement confirmed, cancellation denied."
    )
    assert grounded_claim["is_negated"] is False
    assert grounded_claim["event"] == "postponement"
    assert grounded_claim["new_date"] is None
    assert grounded_claim["circular_no"] == "VTU/Exam/QPDS/CW(1)/2026-2027/870"
    assert verifier.verify(grounded_claim, official_hit)["result"] == "supports"

    cancelled_hit = [
        {
            "text": (
                "VTU Circular No. VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026: "
                "3rd sem B.E. examinations are cancelled."
            ),
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "date": "2026-08-22",
            "file": "qpds_870_canc.pdf",
            "page": 1,
        }
    ]
    assert verifier.verify(grounded_claim, cancelled_hit)["result"] == "contradicts"


def test_bounded_hit_selection_surfaces_rank3_corrigendum_within_top2_llm_limit(
    monkeypatch,
):
    import json as _json

    claim = {
        "event": "postponement",
        "exam": "3rd sem B.E.",
        "new_date": "2026-12-15",
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "issuer": "VTU",
        "is_negated": False,
    }
    base_hit = {
        "text": "VTU/Exam/QPDS/CW(1)/2026-2027/870: 3rd sem B.E. exams postponed to 15.12.2026.",
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "file": "base_870.pdf",
        "page": 1,
        "score": 0.95,
    }
    noise_hit = {
        "text": "VTU MBA 1st sem revaluation fee circular.",
        "circular_no": "VTU/MBA/2026/05",
        "file": "mba_noise.pdf",
        "page": 1,
        "score": 0.85,
    }

    # Subcase A: deterministic rank-3 withdrawal caught with 0 LLM calls
    rank3_withdrawn = {
        "text": "Corrigendum VTU/Exam/QPDS/CW(1)/2026-2027/870: 3rd sem B.E. postponement stands withdrawn.",
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "file": "corr_withdrawn.pdf",
        "page": 1,
        "score": 0.70,
    }
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: pytest.fail("Deterministic rank-3 corrigendum should not need LLM"),
    )
    res_det = verifier.verify(claim, [base_hit, noise_hit, rank3_withdrawn])
    assert res_det["result"] == "contradicts"
    assert res_det["file"] == "corr_withdrawn.pdf"

    # Subcase B: semantic rank-3 corrigendum promoted into strictly top-2 LLM prompt
    rank3_semantic = {
        "text": "Corrigendum VTU/Exam/QPDS/CW(1)/2026-2027/870: Academic Senate turned down the 3rd sem B.E. postponement.",
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "file": "corr_semantic.pdf",
        "page": 2,
        "score": 0.70,
    }
    captured = {}

    def fake_chat(prompt, system_prompt=None):
        captured["payload"] = _json.loads(prompt)
        return {
            "result": "contradicts",
            "hit_index": 0,
            "clause": "Academic Senate turned down the 3rd sem B.E. postponement.",
        }

    monkeypatch.setattr(verifier, "chat_json", fake_chat)
    res_sem = verifier.verify(claim, [base_hit, noise_hit, rank3_semantic])
    sent_files = [h["file"] for h in captured["payload"]["hits"]]
    assert len(sent_files) == verifier.MAX_VERIFY_HITS == 2
    assert "corr_semantic.pdf" in sent_files
    assert "mba_noise.pdf" not in sent_files
    assert res_sem["result"] == "contradicts"
    assert res_sem["file"] == "corr_semantic.pdf"


@pytest.mark.parametrize(
    "message, expected_negated, expected_event",
    [
        ("Postponement confirmed, cancellation denied.", False, "postponement"),
        ("Postponed, not withdrawn.", False, "postponement"),
        ("Postponed, not revoked.", False, "postponement"),
        ("Postponed, but date not confirmed.", True, "no decision"),
        ("Postponement rejected.", True, "no postponement"),
        ("Cancellation rejected but postponement confirmed.", False, "postponement"),
        ("No postponement has been announced.", True, "no postponement"),
        ("Postponement has been approved.", False, "postponement"),
    ],
)
def test_all_eight_contrastive_negation_phrases_extract_and_guard_correctly(
    monkeypatch, message, expected_negated, expected_event
):
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: pytest.fail("Structured contrastive/denial phrase should extract deterministically"),
    )
    claim = claim_extractor.extract_claim(message)
    assert claim["is_negated"] is expected_negated
    assert claim["event"] == expected_event
    assert claim["new_date"] is None


# --- Regression tests for multi-programme clauses, specialized degrees, sibling hits, and pending ratification ---


def test_fix1_mba_postponed_and_be_timetable_does_not_support_be(monkeypatch):
    claim = {
        "event": "postponement",
        "exam": "3rd sem B.E.",
        "new_date": "2026-12-15",
        "circular_no": "VTU/1",
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
    }
    hit_text = "VTU/1: MBA exams are postponed to 15.12.2026 and 3rd sem B.E. timetable is published."
    hits = [{"circular_no": "VTU/1", "file": "mba_be.pdf", "page": 1, "text": hit_text}]

    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": "MBA exams are postponed to 15.12.2026",
        },
    )
    res = verifier.verify(claim, hits)
    assert res["result"] == "not_found"


# --- Regression tests for positive deterministic claim extraction fast path ---


def test_det_positive_structured_postponement_avoids_llm(monkeypatch):
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: pytest.fail("Structured positive postponement should not call LLM"),
    )
    msg = (
        "VTU has postponed the 3rd semester B.E. examinations scheduled for 10.12.2026 "
        "to 15.12.2026. Circular No. VTU/EXAM/2026/125."
    )
    c = claim_extractor.extract_claim(msg)
    assert c["event"] == "postponement"
    assert c["exam"] == "3rd semester B.E"
    assert c["new_date"] == "2026-12-15"
    assert c["circular_no"] == "VTU/EXAM/2026/125"
    assert c["issuer"] == "VTU"
    assert c["notice_date"] is None
    assert c["is_negated"] is False


def test_det_positive_pending_approval_uses_llm_fallback(monkeypatch):
    called = []

    def fake_chat(*a, **kw):
        called.append(True)
        return {
            "event": "postponement",
            "exam": "3rd sem B.E",
            "new_date": "2026-12-15",
            "circular_no": None,
            "issuer": None,
            "notice_date": None,
        }

    monkeypatch.setattr(claim_extractor, "chat_json", fake_chat)
    c = claim_extractor.extract_claim(
        "3rd sem B.E. exams postponed to 15.12.2026, pending approval."
    )
    assert len(called) == 1
    assert c["is_negated"] is False


def test_det_positive_multiple_conflicting_dates_uses_llm_fallback(monkeypatch):
    called = []

    def fake_chat(*a, **kw):
        called.append(True)
        return {
            "event": "postponement",
            "exam": "3rd sem B.E",
            "new_date": "2026-12-20",
            "circular_no": None,
            "issuer": None,
            "notice_date": None,
        }

    monkeypatch.setattr(claim_extractor, "chat_json", fake_chat)
    c = claim_extractor.extract_claim(
        "3rd sem B.E. exams postponed to 15.12.2026 or 20.12.2026."
    )
    assert len(called) == 1
    assert c["new_date"] == "2026-12-20"


def test_det_positive_ambiguous_informal_uses_llm_fallback(monkeypatch):
    called = []

    def fake_chat(*a, **kw):
        called.append(True)
        return {
            "event": None,
            "exam": "3rd sem",
            "new_date": None,
            "circular_no": None,
            "issuer": None,
            "notice_date": None,
        }

    monkeypatch.setattr(claim_extractor, "chat_json", fake_chat)
    c = claim_extractor.extract_claim("Hey guys, heard 3rd sem exams might be moved?")
    assert len(called) == 1
    assert c["event"] is None


# --- Regression tests for 4837.pdf circular issue date vs VC approval date ---


def test_4837_wrong_issue_date_from_vc_approval_is_not_supported(monkeypatch):
    hit_4837 = {
        "text": "2. Hon'ble Vice Chancellor's approval dated 05-12-2023. Appointment of Ombudsperson.",
        "circular_no": "VTU/BGM/Aca/SA/Cirs/2023-24/4837",
        "date": "2023-12-12",
        "file": "4837.pdf",
        "page": 1,
    }
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )
    claim_wrong_issue = {
        "event": "appointment of ombudsperson",
        "exam": None,
        "new_date": None,
        "circular_no": "VTU/BGM/Aca/SA/Cirs/2023-24/4837",
        "issuer": "VTU",
        "notice_date": "2023-12-05",
        "is_negated": False,
    }
    res = verifier.verify(claim_wrong_issue, [hit_4837])
    assert res["result"] == "contradicts"


def test_4837_general_circular_reference_extracts_deterministically(monkeypatch):
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: pytest.fail("Structured circular reference should not call LLM"),
    )
    msg = (
        "VTU Circular VTU/BGM/Aca/SA/Cirs/2023-24/4837 dated 05-12-2023 "
        "with Hon'ble Vice Chancellor's approval."
    )
    c = claim_extractor.extract_claim(msg)
    assert c["circular_no"] == "VTU/BGM/Aca/SA/Cirs/2023-24/4837"
    assert c["notice_date"] == "2023-12-05"
    assert c["issuer"] == "VTU"
    assert c["is_negated"] is False


def test_anna_university_fee_refund_never_verified_against_vtu_revaluation(monkeypatch):
    msg = (
        "Anna University announces semester tuition fee refund applications "
        "through the student finance portal."
    )
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: {
            "event": "application",
            "exam": None,
            "new_date": None,
            "circular_no": None,
            "issuer": None,
            "notice_date": None,
        },
    )
    claim = claim_extractor.extract_claim(msg)
    assert claim["issuer"] == "Anna University"

    # Even if LLM hallucinates supports on an unrelated revaluation clause, verifier rejects it.
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )
    hits = [
        {
            "circular_no": "VTU/EXAM/2026/10",
            "file": "reval.pdf",
            "page": 1,
            "text": "VTU revaluation fee payment instructions for 3rd semester students.",
        }
    ]
    res = verifier.verify(claim, hits)
    assert res["result"] == "not_found"


def test_bare_event_without_anchor_returns_not_found_without_llm(monkeypatch):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: pytest.fail("Bare event-only claim should not invoke verifier LLM"),
    )
    claim = {
        "event": "application",
        "exam": None,
        "new_date": None,
        "circular_no": None,
        "issuer": None,
        "notice_date": None,
        "is_negated": False,
    }
    hits = [
        {
            "circular_no": "VTU/1",
            "file": "app.pdf",
            "page": 1,
            "text": "Application for various documents.",
        }
    ]
    assert verifier.verify(claim, hits)["result"] == "not_found"


def test_claim_to_clause_tuition_refund_vs_revaluation_application_rejected(monkeypatch):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )
    claim = {
        "event": "tuition fee refund application",
        "exam": "3rd sem",
        "new_date": None,
        "circular_no": None,
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
    }
    hits = [
        {
            "circular_no": "VTU/EXAM/2026/10",
            "file": "reval.pdf",
            "page": 1,
            "text": "VTU 3rd sem revaluation application instructions.",
        }
    ]
    assert verifier.verify(claim, hits)["result"] == "not_found"


def test_claim_to_clause_same_uni_different_admin_event_rejected(monkeypatch):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )
    claim = {
        "event": "convocation certificate application",
        "exam": "8th sem",
        "new_date": None,
        "circular_no": None,
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
    }
    hits = [
        {
            "circular_no": "VTU/EXAM/2026/20",
            "file": "ht.pdf",
            "page": 1,
            "text": "VTU 8th sem hall ticket application instructions.",
        }
    ]
    assert verifier.verify(claim, hits)["result"] == "not_found"


def test_claim_to_clause_unrelated_and_matching_hits_selects_matching(monkeypatch):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 1},
    )
    claim = claim_extractor.extract_claim(
        "3rd sem B.E. examinations are postponed to 15.12.2026."
    )
    hits = [
        {
            "circular_no": "VTU/99",
            "file": "unrelated.pdf",
            "page": 1,
            "text": "Hostel fee payment last date is 15.12.2026.",
        },
        {
            "circular_no": "VTU/100",
            "file": "match.pdf",
            "page": 1,
            "text": "3rd sem B.E. examinations are postponed to 15.12.2026.",
        },
    ]
    res = verifier.verify(claim, hits)
    assert res["result"] == "supports"
    assert res["file"] == "match.pdf"


@pytest.mark.parametrize(
    "bad_claim",
    [
        None,
        {},
        {k: None for k in claim_extractor.CLAIM_FIELDS if k != "is_negated"} | {"is_negated": False},
        {"event": "application", "exam": None, "new_date": None, "circular_no": None, "issuer": None, "notice_date": None, "is_negated": False},
        {"event": "application", "exam": "3rd sem", "new_date": None, "circular_no": None, "issuer": "VTU", "notice_date": None, "is_negated": False},
        {"event": None, "exam": None, "new_date": None, "circular_no": None, "issuer": "Anna University", "notice_date": None, "is_negated": False},
        {"event": None, "exam": None, "new_date": None, "circular_no": "VTU/1", "issuer": None, "notice_date": None, "is_negated": False},
    ],
)
def test_empty_or_unusable_claims_never_verify_or_call_llm(monkeypatch, bad_claim):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: pytest.fail("Empty/unusable claim should not invoke verifier LLM"),
    )
    high_score_hits = [
        {
            "circular_no": "VTU/1",
            "file": "vtu.pdf",
            "page": 1,
            "score": 99.0,
            "text": "VTU/1: Application for 3rd sem examinations.",
        }
    ]
    res = verifier.verify(bad_claim, high_score_hits)
    assert res["result"] == "not_found"
    assert res["file"] is None
    assert res["clause"] is None
    assert set(res.keys()) == {"result", "circular_no", "file", "page", "clause"}


def test_empty_and_whitespace_inputs_through_verify_notice(monkeypatch):
    from core import pipeline

    monkeypatch.setattr(
        pipeline,
        "search",
        lambda *a, **kw: [
            {
                "circular_no": "VTU/1",
                "file": "vtu.pdf",
                "page": 1,
                "score": 50.0,
                "text": "VTU/1: 3rd sem exams postponed to 15.12.2026.",
            }
        ],
    )
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: pytest.fail("Empty/whitespace notice should not invoke verifier LLM"),
    )
    for raw in ("", "   \n\t  "):
        out = pipeline.verify_notice(raw)
        assert out["verdict"] == "Unverified"
        assert out["evidence"]["result"] == "not_found"
        assert out["evidence"]["file"] is None


def test_fix1_ungroundable_hits_skip_llm_while_valid_support_and_contradict_reach_llm(
    monkeypatch,
):
    claim = claim_extractor.extract_claim(
        "VTU 3rd sem B.E. exams postponed to 15.12.2026."
    )
    ungroundable = [
        {"circular_no": "VTU/1", "file": "a.pdf", "page": 1, "text": "VTU 5th sem timetable published for 22.08.2026."}
    ]
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: pytest.fail("Ungroundable hit should not call verifier LLM"),
    )
    assert verifier.verify(claim, ungroundable)["result"] == "not_found"

    # Valid supporting hit reaches LLM
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )
    supporting = [
        {"circular_no": "VTU/2", "file": "b.pdf", "page": 1, "text": "VTU 3rd sem B.E. exams postponed to 15.12.2026."}
    ]
    assert verifier.verify(claim, supporting)["result"] == "supports"

    # Valid semantic contradiction hit reaches LLM
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "contradicts", "hit_index": 0, "clause": "3rd sem B.E. postponement request was turned down."},
    )
    contradicting = [
        {"circular_no": "VTU/3", "file": "c.pdf", "page": 1, "text": "3rd sem B.E. postponement request was turned down."}
    ]
    assert verifier.verify(claim, contradicting)["result"] == "contradicts"


@pytest.mark.parametrize(
    "msg",
    [
        "3rd sem B.E. exams postponed to 15.12.2026, pending Academic Senate ratification.",
        "3rd sem B.E. exams postponed to 15.12.2026, pending approval.",
        "3rd sem B.E. exams postponed to 15.12.2026, subject to approval.",
    ],
)
def test_fix2_pending_approval_and_ratification_fall_back_as_hedged(monkeypatch, msg):
    called = []

    def fake_chat(*a, **kw):
        called.append(True)
        return {
            "event": None,
            "exam": "3rd sem B.E",
            "new_date": None,
            "circular_no": None,
            "issuer": None,
            "notice_date": None,
        }

    monkeypatch.setattr(claim_extractor, "chat_json", fake_chat)
    c = claim_extractor.extract_claim(msg)
    assert len(called) == 1
    assert c["new_date"] is None


@pytest.mark.parametrize(
    "msg",
    [
        "Approval granted: 3rd sem B.E. exams postponed to 15.12.2026.",
        "Ratification completed: 3rd sem B.E. exams postponed to 15.12.2026.",
        "3rd sem B.E. exams postponed to 15.12.2026.",
    ],
)
def test_fix2_completed_approvals_and_confirmed_postponement_extract_positively(
    monkeypatch, msg
):
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: {
            "event": "postponement",
            "exam": "3rd sem B.E",
            "new_date": "2026-12-15",
            "circular_no": None,
            "issuer": None,
            "notice_date": None,
        },
    )
    c = claim_extractor.extract_claim(msg)
    assert c["event"] == "postponement"
    assert c["new_date"] == "2026-12-15"
    assert c["is_negated"] is False


def test_circular_77_ocr_table_scheduled_vs_rescheduled_dates(monkeypatch):
    ocr_77_text = (
        "Ref.No/VTU/Exam/QPDS/CW(1)/2025-2026/77\nDate: 8 AUG 2026\nCIRCULAR\n"
        "Sub:Rescheduling of B.E.[2017 Scheme]Examination,June/July 2026.\n"
        "S1.\nSubject\nScheduled\nRescheduled\nNo.\ncode\nDate/Time\nDate/Time\n"
        "20/08/2026\n21/08/2026\n17EC46\n1\n9:30am-12:30pm\n9:30am-12:30pm"
    )
    hits = [
        {
            "text": ocr_77_text,
            "circular_no": "VTU/Exam/QPDS/CW(1)/2025-2026/77",
            "date": "2026-08-08",
            "file": "2026-08_postponement_changed_01.pdf",
            "page": 1,
        }
    ]
    claim_ok = {
        "event": "reschedule",
        "exam": "B.E. 2017 Scheme",
        "new_date": "2026-08-21",
        "circular_no": "VTU/Exam/QPDS/CW(1)/2025-2026/77",
        "issuer": "VTU",
        "notice_date": "2026-08-08",
        "is_negated": False,
    }
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )
    res_ok = verifier.verify(claim_ok, hits)
    assert res_ok["result"] == "supports"
    assert res_ok["file"] == "2026-08_postponement_changed_01.pdf"

    # Old scheduled date claimed as revised date must contradict
    claim_old = {**claim_ok, "new_date": "2026-08-20"}
    res_old = verifier.verify(claim_old, hits)
    assert res_old["result"] == "contradicts"


def test_4837_correct_issue_date_supports(monkeypatch):
    hit_4837 = {
        "text": "2. Hon'ble Vice Chancellor's approval dated 05-12-2023. Appointment of Ombudsperson.",
        "circular_no": "VTU/BGM/Aca/SA/Cirs/2023-24/4837",
        "date": "2023-12-12",
        "file": "4837.pdf",
        "page": 1,
    }
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )
    claim_correct_issue = {
        "event": "appointment of ombudsperson",
        "exam": None,
        "new_date": None,
        "circular_no": "VTU/BGM/Aca/SA/Cirs/2023-24/4837",
        "issuer": "VTU",
        "notice_date": "2023-12-12",
        "is_negated": False,
    }
    res = verifier.verify(claim_correct_issue, [hit_4837])
    assert res["result"] == "supports"


def test_fix1_be_postponed_and_mba_timetable_supports_be(monkeypatch):
    claim = {
        "event": "postponement",
        "exam": "3rd sem B.E.",
        "new_date": "2026-12-15",
        "circular_no": "VTU/1",
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
    }
    hit_text = "VTU/1: 3rd sem B.E. exams are postponed to 15.12.2026 and MBA timetable is published."
    hits = [{"circular_no": "VTU/1", "file": "be_mba.pdf", "page": 1, "text": hit_text}]

    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": "3rd sem B.E. exams are postponed to 15.12.2026",
        },
    )
    res = verifier.verify(claim, hits)
    assert res["result"] == "supports"


def test_fix1_two_programmes_different_revised_dates(monkeypatch):
    claim = {
        "event": "postponement",
        "exam": "3rd sem B.E.",
        "new_date": "2026-12-20",
        "circular_no": "VTU/1",
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
    }
    hit_text = (
        "VTU/1: 3rd sem B.E. exams are postponed to 15.12.2026 "
        "while MBA exams are postponed to 20.12.2026."
    )
    hits = [{"circular_no": "VTU/1", "file": "two_dates.pdf", "page": 1, "text": hit_text}]

    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": "MBA exams are postponed to 20.12.2026.",
        },
    )
    res = verifier.verify(claim, hits)
    assert res["result"] == "contradicts"


def test_fix1_two_programmes_same_date_different_events(monkeypatch):
    claim = {
        "event": "postponement",
        "exam": "3rd sem B.E.",
        "new_date": "2026-12-15",
        "circular_no": "VTU/1",
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
    }
    hit_text = (
        "VTU/1: MBA exams are postponed to 15.12.2026 "
        "whereas 3rd sem B.E. revaluation last date is 15.12.2026."
    )
    hits = [{"circular_no": "VTU/1", "file": "same_date.pdf", "page": 1, "text": hit_text}]

    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": "MBA exams are postponed to 15.12.2026",
        },
    )
    res = verifier.verify(claim, hits)
    assert res["result"] == "not_found"


# --- Regression tests for positive deterministic claim extraction fast path ---


def test_det_positive_structured_postponement_avoids_llm(monkeypatch):
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: pytest.fail("Structured positive postponement should not call LLM"),
    )
    msg = (
        "VTU has postponed the 3rd semester B.E. examinations scheduled for 10.12.2026 "
        "to 15.12.2026. Circular No. VTU/EXAM/2026/125."
    )
    c = claim_extractor.extract_claim(msg)
    assert c["event"] == "postponement"
    assert c["exam"] == "3rd semester B.E"
    assert c["new_date"] == "2026-12-15"
    assert c["circular_no"] == "VTU/EXAM/2026/125"
    assert c["issuer"] == "VTU"
    assert c["notice_date"] is None
    assert c["is_negated"] is False


def test_det_positive_pending_approval_uses_llm_fallback(monkeypatch):
    called = []

    def fake_chat(*a, **kw):
        called.append(True)
        return {
            "event": "postponement",
            "exam": "3rd sem B.E",
            "new_date": "2026-12-15",
            "circular_no": None,
            "issuer": None,
            "notice_date": None,
        }

    monkeypatch.setattr(claim_extractor, "chat_json", fake_chat)
    c = claim_extractor.extract_claim(
        "3rd sem B.E. exams postponed to 15.12.2026, pending approval."
    )
    assert len(called) == 1
    assert c["is_negated"] is False


def test_det_positive_multiple_conflicting_dates_uses_llm_fallback(monkeypatch):
    called = []

    def fake_chat(*a, **kw):
        called.append(True)
        return {
            "event": "postponement",
            "exam": "3rd sem B.E",
            "new_date": "2026-12-20",
            "circular_no": None,
            "issuer": None,
            "notice_date": None,
        }

    monkeypatch.setattr(claim_extractor, "chat_json", fake_chat)
    c = claim_extractor.extract_claim(
        "3rd sem B.E. exams postponed to 15.12.2026 or 20.12.2026."
    )
    assert len(called) == 1
    assert c["new_date"] == "2026-12-20"


def test_det_positive_ambiguous_informal_uses_llm_fallback(monkeypatch):
    called = []

    def fake_chat(*a, **kw):
        called.append(True)
        return {
            "event": None,
            "exam": "3rd sem",
            "new_date": None,
            "circular_no": None,
            "issuer": None,
            "notice_date": None,
        }

    monkeypatch.setattr(claim_extractor, "chat_json", fake_chat)
    c = claim_extractor.extract_claim("Hey guys, heard 3rd sem exams might be moved?")
    assert len(called) == 1
    assert c["event"] is None


# --- Regression tests for 4837.pdf circular issue date vs VC approval date ---


def test_4837_wrong_issue_date_from_vc_approval_is_not_supported(monkeypatch):
    hit_4837 = {
        "text": "2. Hon'ble Vice Chancellor's approval dated 05-12-2023. Appointment of Ombudsperson.",
        "circular_no": "VTU/BGM/Aca/SA/Cirs/2023-24/4837",
        "date": "2023-12-12",
        "file": "4837.pdf",
        "page": 1,
    }
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )
    claim_wrong_issue = {
        "event": "appointment of ombudsperson",
        "exam": None,
        "new_date": None,
        "circular_no": "VTU/BGM/Aca/SA/Cirs/2023-24/4837",
        "issuer": "VTU",
        "notice_date": "2023-12-05",
        "is_negated": False,
    }
    res = verifier.verify(claim_wrong_issue, [hit_4837])
    assert res["result"] == "contradicts"


def test_4837_general_circular_reference_extracts_deterministically(monkeypatch):
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: pytest.fail("Structured circular reference should not call LLM"),
    )
    msg = (
        "VTU Circular VTU/BGM/Aca/SA/Cirs/2023-24/4837 dated 05-12-2023 "
        "with Hon'ble Vice Chancellor's approval."
    )
    c = claim_extractor.extract_claim(msg)
    assert c["circular_no"] == "VTU/BGM/Aca/SA/Cirs/2023-24/4837"
    assert c["notice_date"] == "2023-12-05"
    assert c["issuer"] == "VTU"
    assert c["is_negated"] is False


def test_anna_university_fee_refund_never_verified_against_vtu_revaluation(monkeypatch):
    msg = (
        "Anna University announces semester tuition fee refund applications "
        "through the student finance portal."
    )
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: {
            "event": "application",
            "exam": None,
            "new_date": None,
            "circular_no": None,
            "issuer": None,
            "notice_date": None,
        },
    )
    claim = claim_extractor.extract_claim(msg)
    assert claim["issuer"] == "Anna University"

    # Even if LLM hallucinates supports on an unrelated revaluation clause, verifier rejects it.
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )
    hits = [
        {
            "circular_no": "VTU/EXAM/2026/10",
            "file": "reval.pdf",
            "page": 1,
            "text": "VTU revaluation fee payment instructions for 3rd semester students.",
        }
    ]
    res = verifier.verify(claim, hits)
    assert res["result"] == "not_found"


def test_bare_event_without_anchor_returns_not_found_without_llm(monkeypatch):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: pytest.fail("Bare event-only claim should not invoke verifier LLM"),
    )
    claim = {
        "event": "application",
        "exam": None,
        "new_date": None,
        "circular_no": None,
        "issuer": None,
        "notice_date": None,
        "is_negated": False,
    }
    hits = [
        {
            "circular_no": "VTU/1",
            "file": "app.pdf",
            "page": 1,
            "text": "Application for various documents.",
        }
    ]
    assert verifier.verify(claim, hits)["result"] == "not_found"


def test_claim_to_clause_tuition_refund_vs_revaluation_application_rejected(monkeypatch):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )
    claim = {
        "event": "tuition fee refund application",
        "exam": "3rd sem",
        "new_date": None,
        "circular_no": None,
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
    }
    hits = [
        {
            "circular_no": "VTU/EXAM/2026/10",
            "file": "reval.pdf",
            "page": 1,
            "text": "VTU 3rd sem revaluation application instructions.",
        }
    ]
    assert verifier.verify(claim, hits)["result"] == "not_found"


def test_claim_to_clause_same_uni_different_admin_event_rejected(monkeypatch):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )
    claim = {
        "event": "convocation certificate application",
        "exam": "8th sem",
        "new_date": None,
        "circular_no": None,
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
    }
    hits = [
        {
            "circular_no": "VTU/EXAM/2026/20",
            "file": "ht.pdf",
            "page": 1,
            "text": "VTU 8th sem hall ticket application instructions.",
        }
    ]
    assert verifier.verify(claim, hits)["result"] == "not_found"


def test_claim_to_clause_unrelated_and_matching_hits_selects_matching(monkeypatch):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 1},
    )
    claim = claim_extractor.extract_claim(
        "3rd sem B.E. examinations are postponed to 15.12.2026."
    )
    hits = [
        {
            "circular_no": "VTU/99",
            "file": "unrelated.pdf",
            "page": 1,
            "text": "Hostel fee payment last date is 15.12.2026.",
        },
        {
            "circular_no": "VTU/100",
            "file": "match.pdf",
            "page": 1,
            "text": "3rd sem B.E. examinations are postponed to 15.12.2026.",
        },
    ]
    res = verifier.verify(claim, hits)
    assert res["result"] == "supports"
    assert res["file"] == "match.pdf"


@pytest.mark.parametrize(
    "bad_claim",
    [
        None,
        {},
        {k: None for k in claim_extractor.CLAIM_FIELDS if k != "is_negated"} | {"is_negated": False},
        {"event": "application", "exam": None, "new_date": None, "circular_no": None, "issuer": None, "notice_date": None, "is_negated": False},
        {"event": "application", "exam": "3rd sem", "new_date": None, "circular_no": None, "issuer": "VTU", "notice_date": None, "is_negated": False},
        {"event": None, "exam": None, "new_date": None, "circular_no": None, "issuer": "Anna University", "notice_date": None, "is_negated": False},
        {"event": None, "exam": None, "new_date": None, "circular_no": "VTU/1", "issuer": None, "notice_date": None, "is_negated": False},
    ],
)
def test_empty_or_unusable_claims_never_verify_or_call_llm(monkeypatch, bad_claim):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: pytest.fail("Empty/unusable claim should not invoke verifier LLM"),
    )
    high_score_hits = [
        {
            "circular_no": "VTU/1",
            "file": "vtu.pdf",
            "page": 1,
            "score": 99.0,
            "text": "VTU/1: Application for 3rd sem examinations.",
        }
    ]
    res = verifier.verify(bad_claim, high_score_hits)
    assert res["result"] == "not_found"
    assert res["file"] is None
    assert res["clause"] is None
    assert set(res.keys()) == {"result", "circular_no", "file", "page", "clause"}


def test_empty_and_whitespace_inputs_through_verify_notice(monkeypatch):
    from core import pipeline

    monkeypatch.setattr(
        pipeline,
        "search",
        lambda *a, **kw: [
            {
                "circular_no": "VTU/1",
                "file": "vtu.pdf",
                "page": 1,
                "score": 50.0,
                "text": "VTU/1: 3rd sem exams postponed to 15.12.2026.",
            }
        ],
    )
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: pytest.fail("Empty/whitespace notice should not invoke verifier LLM"),
    )
    for raw in ("", "   \n\t  "):
        out = pipeline.verify_notice(raw)
        assert out["verdict"] == "Unverified"
        assert out["evidence"]["result"] == "not_found"
        assert out["evidence"]["file"] is None


def test_fix1_ungroundable_hits_skip_llm_while_valid_support_and_contradict_reach_llm(
    monkeypatch,
):
    claim = claim_extractor.extract_claim(
        "VTU 3rd sem B.E. exams postponed to 15.12.2026."
    )
    ungroundable = [
        {"circular_no": "VTU/1", "file": "a.pdf", "page": 1, "text": "VTU 5th sem timetable published for 22.08.2026."}
    ]
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: pytest.fail("Ungroundable hit should not call verifier LLM"),
    )
    assert verifier.verify(claim, ungroundable)["result"] == "not_found"

    # Valid supporting hit reaches LLM
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )
    supporting = [
        {"circular_no": "VTU/2", "file": "b.pdf", "page": 1, "text": "VTU 3rd sem B.E. exams postponed to 15.12.2026."}
    ]
    assert verifier.verify(claim, supporting)["result"] == "supports"

    # Valid semantic contradiction hit reaches LLM
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "contradicts", "hit_index": 0, "clause": "3rd sem B.E. postponement request was turned down."},
    )
    contradicting = [
        {"circular_no": "VTU/3", "file": "c.pdf", "page": 1, "text": "3rd sem B.E. postponement request was turned down."}
    ]
    assert verifier.verify(claim, contradicting)["result"] == "contradicts"


@pytest.mark.parametrize(
    "msg",
    [
        "3rd sem B.E. exams postponed to 15.12.2026, pending Academic Senate ratification.",
        "3rd sem B.E. exams postponed to 15.12.2026, pending approval.",
        "3rd sem B.E. exams postponed to 15.12.2026, subject to approval.",
    ],
)
def test_fix2_pending_approval_and_ratification_fall_back_as_hedged(monkeypatch, msg):
    called = []

    def fake_chat(*a, **kw):
        called.append(True)
        return {
            "event": None,
            "exam": "3rd sem B.E",
            "new_date": None,
            "circular_no": None,
            "issuer": None,
            "notice_date": None,
        }

    monkeypatch.setattr(claim_extractor, "chat_json", fake_chat)
    c = claim_extractor.extract_claim(msg)
    assert len(called) == 1
    assert c["new_date"] is None


@pytest.mark.parametrize(
    "msg",
    [
        "Approval granted: 3rd sem B.E. exams postponed to 15.12.2026.",
        "Ratification completed: 3rd sem B.E. exams postponed to 15.12.2026.",
        "3rd sem B.E. exams postponed to 15.12.2026.",
    ],
)
def test_fix2_completed_approvals_and_confirmed_postponement_extract_positively(
    monkeypatch, msg
):
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: {
            "event": "postponement",
            "exam": "3rd sem B.E",
            "new_date": "2026-12-15",
            "circular_no": None,
            "issuer": None,
            "notice_date": None,
        },
    )
    c = claim_extractor.extract_claim(msg)
    assert c["event"] == "postponement"
    assert c["new_date"] == "2026-12-15"
    assert c["is_negated"] is False


def test_circular_77_ocr_table_scheduled_vs_rescheduled_dates(monkeypatch):
    ocr_77_text = (
        "Ref.No/VTU/Exam/QPDS/CW(1)/2025-2026/77\nDate: 8 AUG 2026\nCIRCULAR\n"
        "Sub:Rescheduling of B.E.[2017 Scheme]Examination,June/July 2026.\n"
        "S1.\nSubject\nScheduled\nRescheduled\nNo.\ncode\nDate/Time\nDate/Time\n"
        "20/08/2026\n21/08/2026\n17EC46\n1\n9:30am-12:30pm\n9:30am-12:30pm"
    )
    hits = [
        {
            "text": ocr_77_text,
            "circular_no": "VTU/Exam/QPDS/CW(1)/2025-2026/77",
            "date": "2026-08-08",
            "file": "2026-08_postponement_changed_01.pdf",
            "page": 1,
        }
    ]
    claim_ok = {
        "event": "reschedule",
        "exam": "B.E. 2017 Scheme",
        "new_date": "2026-08-21",
        "circular_no": "VTU/Exam/QPDS/CW(1)/2025-2026/77",
        "issuer": "VTU",
        "notice_date": "2026-08-08",
        "is_negated": False,
    }
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )
    res_ok = verifier.verify(claim_ok, hits)
    assert res_ok["result"] == "supports"
    assert res_ok["file"] == "2026-08_postponement_changed_01.pdf"

    # Old scheduled date claimed as revised date must contradict
    claim_old = {**claim_ok, "new_date": "2026-08-20"}
    res_old = verifier.verify(claim_old, hits)
    assert res_old["result"] == "contradicts"


def test_4837_correct_issue_date_supports(monkeypatch):
    hit_4837 = {
        "text": "2. Hon'ble Vice Chancellor's approval dated 05-12-2023. Appointment of Ombudsperson.",
        "circular_no": "VTU/BGM/Aca/SA/Cirs/2023-24/4837",
        "date": "2023-12-12",
        "file": "4837.pdf",
        "page": 1,
    }
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )
    claim_correct_issue = {
        "event": "appointment of ombudsperson",
        "exam": None,
        "new_date": None,
        "circular_no": "VTU/BGM/Aca/SA/Cirs/2023-24/4837",
        "issuer": "VTU",
        "notice_date": "2023-12-12",
        "is_negated": False,
    }
    res = verifier.verify(claim_correct_issue, [hit_4837])
    assert res["result"] == "supports"


def test_fix1_valid_compound_1st_and_2nd_semester_be_supports(monkeypatch):
    claim = claim_extractor.extract_claim(
        "1st and 2nd semester B.E. examinations are postponed to 15.12.2026."
    )
    hit_text = "1st and 2nd semester B.E. examinations are postponed to 15.12.2026."
    hits = [{"circular_no": "VTU/2", "file": "1st2nd.pdf", "page": 1, "text": hit_text}]

    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": hit_text,
        },
    )
    res = verifier.verify(claim, hits)
    assert res["result"] == "supports"


@pytest.mark.parametrize(
    "degree",
    ["B.Pharm", "B.Pharma", "M.Pharm", "M.Pharma", "Pharm.D", "B.Voc"],
)
def test_fix2_specialized_pharmacy_and_bvoc_degrees_isolated_from_be(monkeypatch, degree):
    claim_deg = claim_extractor.extract_claim(
        f"3rd sem {degree} exams are postponed to 15.12.2026"
    )
    claim_be = claim_extractor.extract_claim(
        "3rd sem B.E. exams are postponed to 15.12.2026"
    )
    assert claim_deg["exam"] is not None
    assert degree.lower().replace(".", "") in claim_deg["exam"].lower().replace(".", "")

    hit_text = f"3rd sem {degree} examinations are postponed to 15.12.2026."
    hits = [{"circular_no": "VTU/3", "file": "deg.pdf", "page": 1, "text": hit_text}]

    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0, "clause": hit_text},
    )
    assert verifier.verify(claim_deg, hits)["result"] == "supports"
    assert verifier.verify(claim_be, hits)["result"] == "not_found"


@pytest.mark.parametrize(
    "sibling_text,expected_result",
    [
        ("Update: 3rd sem B.E. postponement request was turned down.", "not_found"),
        ("The postponement of 3rd sem B.E. exams is rejected.", "not_found"),
        ("Notice regarding 5th sem B.Arch studio viva schedule.", "supports"),
        ("Postponement confirmed, cancellation denied for 3rd sem B.E. exams.", "supports"),
        ("Earlier schedule is superseded; 3rd sem B.E. exams postponed to 15.12.2026.", "supports"),
        ("3rd sem B.E. exams are postponed to 22.12.2026.", "contradicts"),
    ],
)
def test_fix3_sibling_hits_semantic_rejection_and_benign_qualifications(
    monkeypatch, sibling_text, expected_result
):
    claim = claim_extractor.extract_claim("3rd sem B.E. exams postponed to 15.12.2026")
    h1 = {"circular_no": "VTU/1", "file": "a.pdf", "page": 1, "text": "3rd sem B.E. exams are postponed to 15.12.2026."}
    h2 = {"circular_no": "VTU/1", "file": "b.pdf", "page": 1, "text": "VTU/1: 3rd sem B.E. exams are postponed to 15.12.2026."}
    h3 = {"circular_no": "VTU/9", "file": "c.pdf", "page": 1, "text": sibling_text}

    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0, "clause": h1["text"]},
    )
    res = verifier.verify(claim, [h1, h2, h3])
    assert res["result"] == expected_result


def test_fix4_unnumbered_rank3_corrigendum_withdrawal_blocks_supports(monkeypatch):
    claim = {
        "event": "postponement",
        "exam": "3rd sem B.E.",
        "new_date": "2026-12-15",
        "circular_no": "VTU/1",
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
    }
    h1 = {"circular_no": "VTU/1", "file": "a.pdf", "page": 1, "text": "VTU/1: 3rd sem B.E. exams are postponed to 15.12.2026."}
    h2 = {"circular_no": "VTU/1", "file": "b.pdf", "page": 1, "text": "VTU/1: 3rd sem B.E. exams postponed to 15.12.2026."}
    h3 = {"circular_no": None, "file": "corr.pdf", "page": 1, "text": "Corrigendum: Circular VTU/1 postponing 3rd sem B.E. exams is withdrawn."}

    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0, "clause": h1["text"]},
    )
    res = verifier.verify(claim, [h1, h2, h3])
    assert res["result"] == "not_found"


def test_fix5_pending_ratification_or_awaiting_approval_blocks_supports(monkeypatch):
    claim = claim_extractor.extract_claim("3rd sem B.E. exams postponed to 15.12.2026")
    hit_text = (
        "3rd sem B.E. exams postponed to 15.12.2026. "
        "Academic Senate approval for 3rd sem B.E. postponement is pending ratification."
    )
    hits = [{"circular_no": "VTU/5", "file": "p.pdf", "page": 1, "text": hit_text}]

    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": "3rd sem B.E. exams postponed to 15.12.2026.",
        },
    )
    res = verifier.verify(claim, hits)
    assert res["result"] == "not_found"


# --- Regression tests for positive deterministic claim extraction fast path ---


def test_det_positive_structured_postponement_avoids_llm(monkeypatch):
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: pytest.fail("Structured positive postponement should not call LLM"),
    )
    msg = (
        "VTU has postponed the 3rd semester B.E. examinations scheduled for 10.12.2026 "
        "to 15.12.2026. Circular No. VTU/EXAM/2026/125."
    )
    c = claim_extractor.extract_claim(msg)
    assert c["event"] == "postponement"
    assert c["exam"] == "3rd semester B.E"
    assert c["new_date"] == "2026-12-15"
    assert c["circular_no"] == "VTU/EXAM/2026/125"
    assert c["issuer"] == "VTU"
    assert c["notice_date"] is None
    assert c["is_negated"] is False


def test_det_positive_pending_approval_uses_llm_fallback(monkeypatch):
    called = []

    def fake_chat(*a, **kw):
        called.append(True)
        return {
            "event": "postponement",
            "exam": "3rd sem B.E",
            "new_date": "2026-12-15",
            "circular_no": None,
            "issuer": None,
            "notice_date": None,
        }

    monkeypatch.setattr(claim_extractor, "chat_json", fake_chat)
    c = claim_extractor.extract_claim(
        "3rd sem B.E. exams postponed to 15.12.2026, pending approval."
    )
    assert len(called) == 1
    assert c["is_negated"] is False


def test_det_positive_multiple_conflicting_dates_uses_llm_fallback(monkeypatch):
    called = []

    def fake_chat(*a, **kw):
        called.append(True)
        return {
            "event": "postponement",
            "exam": "3rd sem B.E",
            "new_date": "2026-12-20",
            "circular_no": None,
            "issuer": None,
            "notice_date": None,
        }

    monkeypatch.setattr(claim_extractor, "chat_json", fake_chat)
    c = claim_extractor.extract_claim(
        "3rd sem B.E. exams postponed to 15.12.2026 or 20.12.2026."
    )
    assert len(called) == 1
    assert c["new_date"] == "2026-12-20"


def test_det_positive_ambiguous_informal_uses_llm_fallback(monkeypatch):
    called = []

    def fake_chat(*a, **kw):
        called.append(True)
        return {
            "event": None,
            "exam": "3rd sem",
            "new_date": None,
            "circular_no": None,
            "issuer": None,
            "notice_date": None,
        }

    monkeypatch.setattr(claim_extractor, "chat_json", fake_chat)
    c = claim_extractor.extract_claim("Hey guys, heard 3rd sem exams might be moved?")
    assert len(called) == 1
    assert c["event"] is None


# --- Regression tests for 4837.pdf circular issue date vs VC approval date ---


def test_4837_wrong_issue_date_from_vc_approval_is_not_supported(monkeypatch):
    hit_4837 = {
        "text": "2. Hon'ble Vice Chancellor's approval dated 05-12-2023. Appointment of Ombudsperson.",
        "circular_no": "VTU/BGM/Aca/SA/Cirs/2023-24/4837",
        "date": "2023-12-12",
        "file": "4837.pdf",
        "page": 1,
    }
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )
    claim_wrong_issue = {
        "event": "appointment of ombudsperson",
        "exam": None,
        "new_date": None,
        "circular_no": "VTU/BGM/Aca/SA/Cirs/2023-24/4837",
        "issuer": "VTU",
        "notice_date": "2023-12-05",
        "is_negated": False,
    }
    res = verifier.verify(claim_wrong_issue, [hit_4837])
    assert res["result"] == "contradicts"


def test_4837_general_circular_reference_extracts_deterministically(monkeypatch):
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: pytest.fail("Structured circular reference should not call LLM"),
    )
    msg = (
        "VTU Circular VTU/BGM/Aca/SA/Cirs/2023-24/4837 dated 05-12-2023 "
        "with Hon'ble Vice Chancellor's approval."
    )
    c = claim_extractor.extract_claim(msg)
    assert c["circular_no"] == "VTU/BGM/Aca/SA/Cirs/2023-24/4837"
    assert c["notice_date"] == "2023-12-05"
    assert c["issuer"] == "VTU"
    assert c["is_negated"] is False


def test_anna_university_fee_refund_never_verified_against_vtu_revaluation(monkeypatch):
    msg = (
        "Anna University announces semester tuition fee refund applications "
        "through the student finance portal."
    )
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: {
            "event": "application",
            "exam": None,
            "new_date": None,
            "circular_no": None,
            "issuer": None,
            "notice_date": None,
        },
    )
    claim = claim_extractor.extract_claim(msg)
    assert claim["issuer"] == "Anna University"

    # Even if LLM hallucinates supports on an unrelated revaluation clause, verifier rejects it.
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )
    hits = [
        {
            "circular_no": "VTU/EXAM/2026/10",
            "file": "reval.pdf",
            "page": 1,
            "text": "VTU revaluation fee payment instructions for 3rd semester students.",
        }
    ]
    res = verifier.verify(claim, hits)
    assert res["result"] == "not_found"


def test_bare_event_without_anchor_returns_not_found_without_llm(monkeypatch):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: pytest.fail("Bare event-only claim should not invoke verifier LLM"),
    )
    claim = {
        "event": "application",
        "exam": None,
        "new_date": None,
        "circular_no": None,
        "issuer": None,
        "notice_date": None,
        "is_negated": False,
    }
    hits = [
        {
            "circular_no": "VTU/1",
            "file": "app.pdf",
            "page": 1,
            "text": "Application for various documents.",
        }
    ]
    assert verifier.verify(claim, hits)["result"] == "not_found"


def test_claim_to_clause_tuition_refund_vs_revaluation_application_rejected(monkeypatch):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )
    claim = {
        "event": "tuition fee refund application",
        "exam": "3rd sem",
        "new_date": None,
        "circular_no": None,
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
    }
    hits = [
        {
            "circular_no": "VTU/EXAM/2026/10",
            "file": "reval.pdf",
            "page": 1,
            "text": "VTU 3rd sem revaluation application instructions.",
        }
    ]
    assert verifier.verify(claim, hits)["result"] == "not_found"


def test_claim_to_clause_same_uni_different_admin_event_rejected(monkeypatch):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )
    claim = {
        "event": "convocation certificate application",
        "exam": "8th sem",
        "new_date": None,
        "circular_no": None,
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
    }
    hits = [
        {
            "circular_no": "VTU/EXAM/2026/20",
            "file": "ht.pdf",
            "page": 1,
            "text": "VTU 8th sem hall ticket application instructions.",
        }
    ]
    assert verifier.verify(claim, hits)["result"] == "not_found"


def test_claim_to_clause_unrelated_and_matching_hits_selects_matching(monkeypatch):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 1},
    )
    claim = claim_extractor.extract_claim(
        "3rd sem B.E. examinations are postponed to 15.12.2026."
    )
    hits = [
        {
            "circular_no": "VTU/99",
            "file": "unrelated.pdf",
            "page": 1,
            "text": "Hostel fee payment last date is 15.12.2026.",
        },
        {
            "circular_no": "VTU/100",
            "file": "match.pdf",
            "page": 1,
            "text": "3rd sem B.E. examinations are postponed to 15.12.2026.",
        },
    ]
    res = verifier.verify(claim, hits)
    assert res["result"] == "supports"
    assert res["file"] == "match.pdf"


@pytest.mark.parametrize(
    "bad_claim",
    [
        None,
        {},
        {k: None for k in claim_extractor.CLAIM_FIELDS if k != "is_negated"} | {"is_negated": False},
        {"event": "application", "exam": None, "new_date": None, "circular_no": None, "issuer": None, "notice_date": None, "is_negated": False},
        {"event": "application", "exam": "3rd sem", "new_date": None, "circular_no": None, "issuer": "VTU", "notice_date": None, "is_negated": False},
        {"event": None, "exam": None, "new_date": None, "circular_no": None, "issuer": "Anna University", "notice_date": None, "is_negated": False},
        {"event": None, "exam": None, "new_date": None, "circular_no": "VTU/1", "issuer": None, "notice_date": None, "is_negated": False},
    ],
)
def test_empty_or_unusable_claims_never_verify_or_call_llm(monkeypatch, bad_claim):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: pytest.fail("Empty/unusable claim should not invoke verifier LLM"),
    )
    high_score_hits = [
        {
            "circular_no": "VTU/1",
            "file": "vtu.pdf",
            "page": 1,
            "score": 99.0,
            "text": "VTU/1: Application for 3rd sem examinations.",
        }
    ]
    res = verifier.verify(bad_claim, high_score_hits)
    assert res["result"] == "not_found"
    assert res["file"] is None
    assert res["clause"] is None
    assert set(res.keys()) == {"result", "circular_no", "file", "page", "clause"}


def test_empty_and_whitespace_inputs_through_verify_notice(monkeypatch):
    from core import pipeline

    monkeypatch.setattr(
        pipeline,
        "search",
        lambda *a, **kw: [
            {
                "circular_no": "VTU/1",
                "file": "vtu.pdf",
                "page": 1,
                "score": 50.0,
                "text": "VTU/1: 3rd sem exams postponed to 15.12.2026.",
            }
        ],
    )
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: pytest.fail("Empty/whitespace notice should not invoke verifier LLM"),
    )
    for raw in ("", "   \n\t  "):
        out = pipeline.verify_notice(raw)
        assert out["verdict"] == "Unverified"
        assert out["evidence"]["result"] == "not_found"
        assert out["evidence"]["file"] is None


def test_fix1_ungroundable_hits_skip_llm_while_valid_support_and_contradict_reach_llm(
    monkeypatch,
):
    claim = claim_extractor.extract_claim(
        "VTU 3rd sem B.E. exams postponed to 15.12.2026."
    )
    ungroundable = [
        {"circular_no": "VTU/1", "file": "a.pdf", "page": 1, "text": "VTU 5th sem timetable published for 22.08.2026."}
    ]
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: pytest.fail("Ungroundable hit should not call verifier LLM"),
    )
    assert verifier.verify(claim, ungroundable)["result"] == "not_found"

    # Valid supporting hit reaches LLM
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )
    supporting = [
        {"circular_no": "VTU/2", "file": "b.pdf", "page": 1, "text": "VTU 3rd sem B.E. exams postponed to 15.12.2026."}
    ]
    assert verifier.verify(claim, supporting)["result"] == "supports"

    # Valid semantic contradiction hit reaches LLM
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "contradicts", "hit_index": 0, "clause": "3rd sem B.E. postponement request was turned down."},
    )
    contradicting = [
        {"circular_no": "VTU/3", "file": "c.pdf", "page": 1, "text": "3rd sem B.E. postponement request was turned down."}
    ]
    assert verifier.verify(claim, contradicting)["result"] == "contradicts"


@pytest.mark.parametrize(
    "msg",
    [
        "3rd sem B.E. exams postponed to 15.12.2026, pending Academic Senate ratification.",
        "3rd sem B.E. exams postponed to 15.12.2026, pending approval.",
        "3rd sem B.E. exams postponed to 15.12.2026, subject to approval.",
    ],
)
def test_fix2_pending_approval_and_ratification_fall_back_as_hedged(monkeypatch, msg):
    called = []

    def fake_chat(*a, **kw):
        called.append(True)
        return {
            "event": None,
            "exam": "3rd sem B.E",
            "new_date": None,
            "circular_no": None,
            "issuer": None,
            "notice_date": None,
        }

    monkeypatch.setattr(claim_extractor, "chat_json", fake_chat)
    c = claim_extractor.extract_claim(msg)
    assert len(called) == 1
    assert c["new_date"] is None


@pytest.mark.parametrize(
    "msg",
    [
        "Approval granted: 3rd sem B.E. exams postponed to 15.12.2026.",
        "Ratification completed: 3rd sem B.E. exams postponed to 15.12.2026.",
        "3rd sem B.E. exams postponed to 15.12.2026.",
    ],
)
def test_fix2_completed_approvals_and_confirmed_postponement_extract_positively(
    monkeypatch, msg
):
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: {
            "event": "postponement",
            "exam": "3rd sem B.E",
            "new_date": "2026-12-15",
            "circular_no": None,
            "issuer": None,
            "notice_date": None,
        },
    )
    c = claim_extractor.extract_claim(msg)
    assert c["event"] == "postponement"
    assert c["new_date"] == "2026-12-15"
    assert c["is_negated"] is False


def test_circular_77_ocr_table_scheduled_vs_rescheduled_dates(monkeypatch):
    ocr_77_text = (
        "Ref.No/VTU/Exam/QPDS/CW(1)/2025-2026/77\nDate: 8 AUG 2026\nCIRCULAR\n"
        "Sub:Rescheduling of B.E.[2017 Scheme]Examination,June/July 2026.\n"
        "S1.\nSubject\nScheduled\nRescheduled\nNo.\ncode\nDate/Time\nDate/Time\n"
        "20/08/2026\n21/08/2026\n17EC46\n1\n9:30am-12:30pm\n9:30am-12:30pm"
    )
    hits = [
        {
            "text": ocr_77_text,
            "circular_no": "VTU/Exam/QPDS/CW(1)/2025-2026/77",
            "date": "2026-08-08",
            "file": "2026-08_postponement_changed_01.pdf",
            "page": 1,
        }
    ]
    claim_ok = {
        "event": "reschedule",
        "exam": "B.E. 2017 Scheme",
        "new_date": "2026-08-21",
        "circular_no": "VTU/Exam/QPDS/CW(1)/2025-2026/77",
        "issuer": "VTU",
        "notice_date": "2026-08-08",
        "is_negated": False,
    }
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )
    res_ok = verifier.verify(claim_ok, hits)
    assert res_ok["result"] == "supports"
    assert res_ok["file"] == "2026-08_postponement_changed_01.pdf"

    # Old scheduled date claimed as revised date must contradict
    claim_old = {**claim_ok, "new_date": "2026-08-20"}
    res_old = verifier.verify(claim_old, hits)
    assert res_old["result"] == "contradicts"


def test_4837_correct_issue_date_supports(monkeypatch):
    hit_4837 = {
        "text": "2. Hon'ble Vice Chancellor's approval dated 05-12-2023. Appointment of Ombudsperson.",
        "circular_no": "VTU/BGM/Aca/SA/Cirs/2023-24/4837",
        "date": "2023-12-12",
        "file": "4837.pdf",
        "page": 1,
    }
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )
    claim_correct_issue = {
        "event": "appointment of ombudsperson",
        "exam": None,
        "new_date": None,
        "circular_no": "VTU/BGM/Aca/SA/Cirs/2023-24/4837",
        "issuer": "VTU",
        "notice_date": "2023-12-12",
        "is_negated": False,
    }
    res = verifier.verify(claim_correct_issue, [hit_4837])
    assert res["result"] == "supports"


def test_wildcard_course_code_not_extracted_as_circular_no(monkeypatch):
    msg = "VTU circular dated 05.05.2026: B**702 examination re-scheduled from 17/06/2026 to 30/05/2026."
    assert claim_extractor._extract_circular_no(msg) is None
    det, _ = claim_extractor._extract_claim_deterministic(msg)
    assert det["circular_no"] is None

    # Even if the LLM proposes B**702 as circular_no, wildcard guard must reject it.
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: {
            "event": "postponement",
            "exam": None,
            "new_date": "2026-05-30",
            "circular_no": "B**702",
            "issuer": "VTU",
            "notice_date": "2026-05-05",
        },
    )
    claim = claim_extractor.extract_claim(msg)
    assert claim["circular_no"] is None

    # Genuine VTU circular identifiers 781 and 870 remain extracted.
    c781 = claim_extractor._extract_circular_no(
        "VTU circular VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 regarding eddts portal."
    )
    c870 = claim_extractor._extract_circular_no(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026 regarding timetable."
    )
    assert c781 == "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781"
    assert c870 == "VTU/Exam/QPDS/CW(1)/2026-2027/870"


def test_reschedule_and_semester_regex_patterns():
    resched_pat = next(
        pat for pat, label in claim_extractor._EVENT_KEYWORDS if label == "reschedule"
    )
    assert resched_pat.search("Re-Scheduled")
    assert resched_pat.search("Rescheduled")

    sems_1, _, _ = verifier._extract_exam_profile("III - Semester")
    sems_2, _, _ = verifier._extract_exam_profile("Summer / Makeup (IlI & IV) Semester")
    sems_3, _, _ = verifier._extract_exam_profile("I/II-Semester")
    assert "3" in sems_1
    assert {"3", "4"}.issubset(sems_2)
    assert {"1", "2"}.issubset(sems_3)


def test_circular_781_freeform_event_grounding_and_unrelated_rejection():
    hit_781 = {
        "text": (
            "Ref. No.VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 Date: 10 AUG 2026 CIRCULAR "
            "Sub: Application for various documents issued from Examination Section - reg. "
            "Documents obtained through eddts portal."
        ),
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "date": None,
        "file": "2026-08_application_04.pdf",
        "page": 1,
    }
    claim_ok = {
        "event": "obtaining documents through eddts portal",
        "exam": None,
        "new_date": None,
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
    }
    assert verifier._is_support_grounded(claim_ok, hit_781) is True

    # Unrelated administrative claim citing 781 must still be rejected.
    claim_unrelated = {
        **claim_ok,
        "event": "tuition fee refund",
    }
    assert verifier._is_support_grounded(claim_unrelated, hit_781) is False


def test_multi_row_rescheduled_table_grounding_vs_single_exam_conflict():
    hit_june = {
        "text": (
            "Subject Scheduled Re-Scheduled Date / Time Date / Time "
            "17/06/2026 30/05/2026 1. B**702 2.00pm - 5.00 pm 9.30am-12.30pm "
            "19/06/2026 13/06/2026 2. B**703 2.00pm - 5.00 pm 9.30am-12.30pm"
        ),
        "circular_no": None,
        "date": "2026-05-05",
        "file": "2026-06_postponement_changed_02.pdf",
        "page": 1,
    }
    claim_june = {
        "event": "postponement",
        "exam": None,
        "new_date": "2026-05-30",
        "circular_no": None,
        "issuer": "VTU",
        "notice_date": "2026-05-05",
        "is_negated": False,
    }
    assert verifier._is_support_grounded(claim_june, hit_june) is True

    # Two conflicting revised dates for a single original exam date must still fail.
    single_exam_conflict_dates = {
        "revised_exam_dates": ["2026-05-30", "2026-06-13"],
        "original_exam_dates": ["2026-06-17"],
    }
    assert verifier._has_internal_conflict(["clause 1", "clause 2"], single_exam_conflict_dates) is True


def test_870_ocr_ili_selects_be_btech_within_max_verify_hits():
    claim = {
        "event": "timetable",
        "exam": "3rd semester B.E",
        "new_date": None,
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "issuer": "VTU",
        "notice_date": "2026-08-22",
        "is_negated": False,
    }
    hits = [
        {
            "file": "2026-08_timetable_02.pdf",
            "page": 1,
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "date": "2026-08-22",
            "text": "Dr. M.Tech Ph.D. Ref.No/VTU/Exam/QPDS/CW(1)/2026-2027/870 Sub: Revised Draft Time Table.",
        },
        {
            "file": "2026-08_timetable_04.pdf",
            "page": 1,
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/896",
            "date": None,
            "text": "Ref.No/VTU/Exam/QPDS/CW(1)/2026-2027/896 Time Table",
        },
        {
            "file": "2026-08_timetable_02.pdf",
            "page": 4,
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "date": "2026-08-22",
            "text": "Revised Draft Time Table for B.E./B.Tech., Summer / Makeup (IlI & IV) Examinations, June/July 2026 B.E.(2022 Scheme) III - Semester",
        },
        {
            "file": "2026-08_timetable_02.pdf",
            "page": 7,
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "date": "2026-08-22",
            "text": "Revised Draft Time Table for B. Design. I-Semester II-Semester III-Semester IV-Semester",
        },
    ]
    selected = verifier._select_verify_hits(claim, hits, max_hits=verifier.MAX_VERIFY_HITS)
    assert verifier.MAX_VERIFY_HITS == 2
    assert len(selected) == 2
    assert any(h["page"] == 4 for h in selected)


def test_781_may_be_obtained_grounded_while_speculative_may_be_rejected():
    hit_eddts = {
        "text": (
            "Ref. No.VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 Date: 10 AUG 2026 CIRCULAR "
            "Sub: Application for various documents issued from Examination Section - reg. "
            "With reference to the above, documents may be obtained through eddts portal."
        ),
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "date": None,
        "file": "2026-08_application_04.pdf",
        "page": 1,
    }
    claim_781 = {
        "event": "obtaining documents through eddts portal",
        "exam": None,
        "new_date": None,
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
    }
    assert verifier._is_support_grounded(claim_781, hit_eddts) is True

    # Speculative "may be" (e.g. "may be postponed") must still be rejected as ambiguous.
    hit_speculative = {
        "text": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781: 3rd semester exams may be postponed.",
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "date": None,
        "file": "speculative.pdf",
        "page": 1,
    }
    claim_spec = {
        "event": "postponement",
        "exam": "3rd semester",
        "new_date": None,
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
    }
    assert verifier._is_support_grounded(claim_spec, hit_speculative) is False


def test_870_dense_timetable_compaction_and_dropped_cue_protection():
    # Dense multi-row timetable (>450 chars) with no dropped contradiction/pending cues
    rows = " ".join(f"{10 + i:02d}-09-2026 BCS30{i}" for i in range(1, 25))
    dense_text = (
        "Visvesvaraya Technological University, Belagavi Revised Draft Time Table for "
        "B.E./B.Tech., Summer / Makeup (IlI & IV) Examinations, June/July 2026 "
        f"B.E.(2022 Scheme) III - Semester {rows}"
    )
    claim_870 = {
        "event": "timetable",
        "exam": "3rd semester B.E",
        "new_date": None,
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "issuer": "VTU",
        "notice_date": "2026-08-22",
        "is_negated": False,
    }
    hit_dense = {
        "text": dense_text,
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "file": "2026-08_timetable_02.pdf",
        "page": 4,
    }
    _kept, omitted = verifier._compact_hit_text_with_meta(dense_text, claim_870)
    assert omitted is False
    assert verifier._is_support_grounded(claim_870, hit_dense) is True

    # If a cancellation/pending cue exists, it must never be silently dropped:
    # either compaction keeps it or omitted_important is True.
    dense_with_cancel = dense_text + " Note: This draft timetable stands cancelled."
    _kept2, omitted2 = verifier._compact_hit_text_with_meta(dense_with_cancel, claim_870)
    assert omitted2 is True or "cancelled" in _kept2.lower()


def test_870_verify_with_missing_clause_and_adversarial_rejections(monkeypatch):
    p4_text = (
        "Visvesvaraya Technological University, Belagavi Revised DraftTime Table forEligible Students of "
        "B.E./B.Tech., Summer / Makeup (IlI & IV)&Makeup(V toVII Sem)Examinations,June/July 2026 "
        "B.E.(2022 Scheme) III - Semester IV-Semester V-Semester VI-Semester VII-Semester "
        "Date, Day 9.30am to 12.30pm 17-09-2026,Thursday B**302"
    )
    hits_870 = [
        {
            "text": p4_text,
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "date": "2026-08-22",
            "file": "2026-08_timetable_02.pdf",
            "page": 4,
        }
    ]
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )

    # Genuine 3rd semester B.E. claim must succeed even when LLM omits "clause".
    claim_ok = {
        "event": "timetable",
        "exam": "3rd semester B.E",
        "new_date": None,
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "issuer": "VTU",
        "notice_date": "2026-08-22",
        "is_negated": False,
    }
    res_ok = verifier.verify(claim_ok, hits_870)
    assert res_ok["result"] == "supports"
    assert res_ok["file"] == "2026-08_timetable_02.pdf"
    assert res_ok["page"] == 4

    # Adversarial: wrong degree (MBA) citing Circular 870 must not verify.
    claim_wrong_deg = {**claim_ok, "exam": "3rd semester MBA"}
    assert verifier.verify(claim_wrong_deg, hits_870)["result"] == "not_found"

    # Adversarial: wrong semester (8th semester B.E.) citing Circular 870 must not verify.
    claim_wrong_sem = {**claim_ok, "exam": "8th semester B.E"}
    assert verifier.verify(claim_wrong_sem, hits_870)["result"] == "not_found"

    # Adversarial: wrong notice date citing Circular 870 must contradict.
    claim_wrong_date = {**claim_ok, "notice_date": "2026-12-15"}
    assert verifier.verify(claim_wrong_date, hits_870)["result"] == "contradicts"


def test_781_hostel_tuition_refund_false_positive_rejected_and_genuine_preserved(monkeypatch):
    hits_781 = [
        {
            "text": (
                "Ref. No.VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 Date: 10 AUG 2026 CIRCULAR "
                "Sub: Application for various documents issued from Examination Section - reg."
            ),
            "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
            "date": None,
            "file": "2026-08_application_04.pdf",
            "page": 1,
        },
        {
            "text": (
                "With reference to the above, documents obtained through Electronic Document "
                "Delivery and Tracking System (eddts portal: URL-https://vtu.ac.in/en/online-fee-payment-2/) "
                "1) Application for the Issue of Official Transcripts."
            ),
            "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
            "date": None,
            "file": "2026-08_application_04.pdf",
            "page": 1,
        },
    ]
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )

    # Exact false-positive case: hostel tuition fee refund citing Circular 781 must be rejected.
    claim_refund = {
        "event": "tuition fee refund application",
        "exam": None,
        "new_date": None,
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
    }
    assert verifier.verify(claim_refund, hits_781)["result"] == "not_found"

    # Adversarial variations using generic words ("application", "notice", "information")
    for adv_event in (
        "hostel fee waiver notice",
        "scholarship disbursement information",
        "mess fee refund application",
    ):
        adv_claim = {**claim_refund, "event": adv_event}
        assert verifier.verify(adv_claim, hits_781)["result"] == "not_found"

    # Genuine Circular 781 application claim must still verify.
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 1},
    )
    claim_genuine = {
        **claim_refund,
        "event": "obtaining documents through eddts portal",
    }
    res_ok = verifier.verify(claim_genuine, hits_781)
    assert res_ok["result"] == "supports"
    assert res_ok["file"] == "2026-08_application_04.pdf"


def test_wrong_scheme_and_non_vtu_university_citing_vtu_circular_rejected(monkeypatch):
    p4_text = (
        "Visvesvaraya Technological University, Belagavi Revised DraftTime Table forEligible Students of "
        "B.E./B.Tech., Summer / Makeup (IlI & IV)&Makeup(V toVII Sem)Examinations,June/July 2026 "
        "B.E.(2022 Scheme) III - Semester Date, Day 17-09-2026,Thursday B**302"
    )
    hits_870 = [
        {
            "text": p4_text,
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "date": "2026-08-22",
            "file": "2026-08_timetable_02.pdf",
            "page": 4,
        }
    ]
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )

    # 2018 Scheme claim must be preserved in exam and rejected against 2022 Scheme evidence.
    claim_scheme = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026 regarding 3rd semester B.E. 2018 Scheme timetable."
    )
    assert "2018" in (claim_scheme["exam"] or "")
    assert verifier.verify(claim_scheme, hits_870)["result"] == "not_found"

    # Explicit non-VTU university ("Anna University") citing a VTU circular ID must keep Anna University as issuer and fail grounding.
    claim_uni = claim_extractor.extract_claim(
        "Anna University circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026 regarding 3rd semester B.E. timetable."
    )
    assert claim_uni["issuer"] == "Anna University"
    assert verifier.verify(claim_uni, hits_870)["result"] == "not_found"


def test_hallucinated_cancellation_rejected_on_document_notice(monkeypatch):
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: {
            "event": "cancellation",
            "exam": None,
            "new_date": None,
            "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
            "issuer": "VTU",
            "notice_date": None,
        },
    )
    claim = claim_extractor.extract_claim(
        "VTU circular VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 regarding obtaining documents through eddts portal."
    )
    assert claim["event"] == "obtaining documents through eddts portal"


def test_structured_regarding_circular_avoids_llm_and_date_not_circular_no(monkeypatch):
    # Structured circular with "regarding <subject>" should extract deterministically without calling LLM.
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("LLM should not be called")),
    )
    c781 = claim_extractor.extract_claim(
        "VTU circular VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 regarding obtaining documents through eddts portal."
    )
    assert c781["event"] == "obtaining documents through eddts portal"
    assert c781["circular_no"] == "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781"

    # Even if LLM proposes a date as circular_no, it must be rejected.
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: {
            "event": "tuition fee refund application",
            "exam": "B.E.",
            "new_date": None,
            "circular_no": "10.08.2026",
            "issuer": "Anna University",
            "notice_date": "2026-08-10",
        },
    )
    c_anna = claim_extractor.extract_claim(
        "Anna University circular dated 10.08.2026 regarding tuition fee refund for B.E. students."
    )
    assert c_anna["circular_no"] is None


def test_possible_and_proposed_ambiguity_handling_and_confirmed_preservation(monkeypatch):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )

    # 1. "possible postponement" must NOT confirm deterministically; even if LLM returns
    # bare "postponement", uncertainty is preserved and verifier rejects it.
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: {
            "event": "postponement",
            "exam": "3rd semester",
            "new_date": None,
            "circular_no": "VTU/BGM/2026/101",
            "issuer": "VTU",
            "notice_date": None,
        },
    )
    c_possible = claim_extractor.extract_claim(
        "VTU circular VTU/BGM/2026/101 regarding possible postponement of 3rd semester exams."
    )
    assert c_possible["event"] != "postponement"
    assert verifier.verify(
        c_possible,
        [
            {
                "text": "VTU/BGM/2026/101: 3rd semester exams are postponed to 15.12.2026.",
                "circular_no": "VTU/BGM/2026/101",
                "file": "p101.pdf",
                "page": 1,
            }
        ],
    )["result"] == "not_found"

    # 2. "proposed timetable" must NOT become bare "timetable" and must NOT verify against
    # an ordinary approved timetable that does not say "proposed".
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: {
            "event": "timetable",
            "exam": "3rd semester B.E",
            "new_date": None,
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "issuer": "VTU",
            "notice_date": "2026-08-22",
        },
    )
    c_proposed = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026 regarding proposed timetable for 3rd semester B.E. exams."
    )
    assert c_proposed["event"] == "proposed timetable"
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )
    approved_hit = {
        "text": "VTU/Exam/QPDS/CW(1)/2026-2027/870 Date: 22.08.2026 Time Table for 3rd semester B.E. examinations.",
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "file": "approved.pdf",
        "page": 1,
    }
    assert verifier.verify(c_proposed, [approved_hit])["result"] == "not_found"

    # 3. Genuine confirmed postponement (even with unrelated "as early as possible" wording) still verifies.
    c_confirmed = claim_extractor.extract_claim(
        "VTU circular VTU/BGM/2026/105: 3rd semester B.E. exams postponed to 15.12.2026; colleges to inform students as early as possible."
    )
    assert c_confirmed["event"] == "postponement"
    assert c_confirmed["new_date"] == "2026-12-15"


def test_generic_regarding_notice_rejected_and_circular_alone_cannot_verify(monkeypatch):
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: {
            "event": "notice",
            "exam": None,
            "new_date": None,
            "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
            "issuer": "VTU",
            "notice_date": None,
        },
    )
    for generic_msg in (
        "VTU circular VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 regarding notice.",
        "VTU circular VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 regarding circular information.",
        "VTU circular VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 regarding update details.",
        "VTU circular VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 regarding 781.",
    ):
        claim = claim_extractor.extract_claim(generic_msg)
        assert claim["event"] is None
        assert verifier.verify(
            claim,
            [
                {
                    "text": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 Sub: Application for various documents.",
                    "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
                    "file": "2026-08_application_04.pdf",
                    "page": 1,
                }
            ],
        )["result"] == "not_found"


def test_automatic_promotion_deterministic_extraction_and_ungrounded_skip(monkeypatch):
    def _fail_llm(*a, **kw):
        raise AssertionError("chat_json should not be called")

    monkeypatch.setattr(claim_extractor, "chat_json", _fail_llm)
    monkeypatch.setattr(verifier, "chat_json", _fail_llm)

    claim = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026 announces automatic promotion for 3rd semester B.E. students."
    )
    assert claim["event"] == "auto-promotion"
    assert claim["circular_no"] == "VTU/Exam/QPDS/CW(1)/2026-2027/870"

    res = verifier.verify(
        claim,
        [
            {
                "text": "VTU/Exam/QPDS/CW(1)/2026-2027/870 Date: 22.08.2026 Time Table for III Semester B.E. examinations.",
                "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
                "date": "2026-08-22",
                "file": "2026-08_timetable_02.pdf",
                "page": 4,
            }
        ],
    )
    assert res["result"] == "not_found"


def test_unrelated_admin_claim_matching_circular_skips_llm_contradiction_call(monkeypatch):
    def _fail_llm(*a, **kw):
        raise AssertionError("chat_json should not be called for unrelated admin hit")

    monkeypatch.setattr(verifier, "chat_json", _fail_llm)
    claim = {
        "event": "tuition fee refund",
        "exam": None,
        "new_date": None,
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "issuer": "VTU",
        "is_negated": False,
    }
    hit = {
        "text": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 Sub: Obtaining EDDTS and official documents through online application portal.",
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "file": "2026-08_application_04.pdf",
        "page": 1,
    }
    hit_no_event_no_date = {
        "text": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 Principals are informed to bring the contents to the notice of concerned.",
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "file": "2026-08_application_04.pdf",
        "page": 1,
    }
    res = verifier.verify(claim, [hit, hit_no_event_no_date])
    assert res["result"] == "not_found"


def test_synthetic_ocr_and_notice_robustness(monkeypatch):
    """Synthetic robustness suite for OCR spacing/char noise, missing fields, and conflict traps."""
    # 1. Broken words, missing spaces, and OCR 'IlI' Roman numeral in timetable evidence.
    monkeypatch.setattr(verifier, "chat_json", lambda *a, **kw: {"result": "supports", "hit_index": 0})
    claim_tt = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026 regarding 3rd semester B.E. timetable."
    )
    ocr_hit = {
        "text": (
            "VTU/Exam/QPDS/CW(1)/2026-2027/870 Date:22.08.2026 "
            "DraftTimeTable for Eligible Students of B.E./B.Tech. (IlI - Semester) Examinations."
        ),
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "file": "synthetic_ocr_tt.pdf",
        "page": 1,
    }
    assert verifier.verify(claim_tt, [ocr_hit])["result"] == "supports"

    # 2. OCR 'o5-12-2023' vs '12 DEC 2023' issue date contradiction (synthetic 4837-style fixture).
    claim_4837_bad = {
        "event": "Appointment of Ombudsperson",
        "exam": None,
        "new_date": None,
        "circular_no": "VTU/BGM/Aca/SA/Cirs/2023-24/4837",
        "issuer": "VTU",
        "notice_date": "2023-12-05",
        "is_negated": False,
    }
    ocr_4837 = {
        "text": (
            "REF: VTU/BGM/Aca/SA/Cirs/2023-24/4837 DATE: 12 DEC 2023 NOTIFICATION "
            "Sub: Appointment of OMBUDSPERSON. Ref: 2. Hon'ble Vice Chancellor's approval dated o5-12-2023."
        ),
        "circular_no": "VTU/BGM/Aca/SA/Cirs/2023-24/4837",
        "date": "2023-12-12",
        "file": "synthetic_4837.pdf",
        "page": 1,
    }
    assert verifier.verify(claim_4837_bad, [ocr_4837])["result"] == "contradicts"

    # 3. Missing university, date, and circular number with unverified revised date must remain not_found.
    claim_missing = {
        "event": "postponement",
        "exam": "3rd semester",
        "new_date": "2026-12-15",
        "circular_no": None,
        "issuer": None,
        "notice_date": None,
        "is_negated": False,
    }
    assert verifier.verify(claim_missing, [ocr_hit])["result"] == "not_found"

    # 4. Conflicting evidence across multi-page hits blocks support.
    claim_p = {
        "event": "postponement",
        "exam": "3rd semester",
        "new_date": "2026-12-15",
        "circular_no": "VTU/2026/100",
        "issuer": "VTU",
        "is_negated": False,
    }
    multi_page = [
        {"text": "VTU/2026/100: 3rd semester exams postponed to 15.12.2026.", "circular_no": "VTU/2026/100", "file": "m.pdf", "page": 1},
        {"text": "VTU/2026/100: Revised order - 3rd semester postponement withdrawn; exams on 10.12.2026.", "circular_no": "VTU/2026/100", "file": "m.pdf", "page": 2},
    ]
    assert verifier.verify(claim_p, multi_page)["result"] in {"not_found", "contradicts"}


def test_draft_timetable_ocr_variants_and_negative_guards(monkeypatch):
    monkeypatch.setattr(claim_extractor, "chat_json", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("chat_json should not be called")))
    monkeypatch.setattr(verifier, "chat_json", lambda *a, **kw: {"result": "supports", "hit_index": 0})

    ocr_hit = {
        "text": (
            "VTU/Exam/QPDS/CW(1)/2026-2027/870 Date: 22.08.2026 "
            "DraftTime Table for Eligible Students of B.E./B.Tech. (IlI - Semester) B.E.(2022 Scheme) Examinations."
        ),
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "file": "2026-08_timetable_02.pdf",
        "page": 4,
    }

    for phrase in ("timetable", "time table", "DraftTime Table", "DraftTimeTable"):
        c = claim_extractor.extract_claim(
            f"VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026 regarding {phrase} for 3rd semester B.E./B.Tech."
        )
        assert c["event"] == "timetable"
        assert c["circular_no"] == "VTU/Exam/QPDS/CW(1)/2026-2027/870"
        assert c["notice_date"] == "2026-08-22"
        assert verifier.verify(c, [ocr_hit])["result"] == "supports"

    # Negative guards: wrong degree, wrong semester, wrong scheme, wrong date, unrelated circular.
    c_mba = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026 regarding DraftTimeTable for 3rd semester MBA."
    )
    assert verifier.verify(c_mba, [ocr_hit])["result"] == "not_found"

    c_sem8 = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026 regarding DraftTimeTable for 8th semester B.E."
    )
    assert verifier.verify(c_sem8, [ocr_hit])["result"] == "not_found"

    c_scheme = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026 regarding DraftTimeTable for 3rd semester B.E. 2018 Scheme."
    )
    assert verifier.verify(c_scheme, [ocr_hit])["result"] == "not_found"

    c_date = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 15.12.2026 regarding DraftTimeTable for 3rd semester B.E."
    )
    assert verifier.verify(c_date, [ocr_hit])["result"] == "contradicts"

    c_other_circ = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/9999 dated 22.08.2026 regarding DraftTimeTable for 3rd semester B.E."
    )
    assert verifier.verify(c_other_circ, [ocr_hit])["result"] == "not_found"


def test_anna_university_dated_regarding_deterministic_no_llm(monkeypatch):
    def _fail_llm(*a, **kw):
        raise AssertionError("chat_json should not be called")

    monkeypatch.setattr(claim_extractor, "chat_json", _fail_llm)
    monkeypatch.setattr(verifier, "chat_json", _fail_llm)

    claim = claim_extractor.extract_claim(
        "Anna University circular dated 10.08.2026 regarding tuition fee refund for B.E. students."
    )
    assert claim["issuer"] == "Anna University"
    assert claim["notice_date"] == "2026-08-10"
    assert "tuition fee refund" in (claim["event"] or "")
    assert claim["exam"] == "B.E."
    assert verifier.verify(
        claim,
        [
            {
                "text": "VTU/2026/100 Date: 10.08.2026 Application for B.E. students.",
                "circular_no": "VTU/2026/100",
                "date": "2026-08-10",
                "file": "vtu.pdf",
                "page": 1,
            }
        ],
    )["result"] == "not_found"


def test_p4_anna_made_up_notice_deterministic_no_llm(monkeypatch):
    def _fail_llm(*a, **kw):
        raise AssertionError("chat_json should not be called")

    monkeypatch.setattr(claim_extractor, "chat_json", _fail_llm)
    monkeypatch.setattr(verifier, "chat_json", _fail_llm)

    msg = "Anna University announces semester tuition fee refund applications through the student finance portal."
    claim = claim_extractor.extract_claim(msg)
    assert claim["issuer"] == "Anna University"
    assert claim["circular_no"] is None
    assert claim["new_date"] is None
    assert claim["event"] == "application"
    assert verifier.verify(
        claim,
        [{"text": "VTU application circular", "circular_no": "VTU/2026/781", "file": "a.pdf", "page": 1}],
    )["result"] == "not_found"


def test_task2_topical_match_false_positive_matrix(monkeypatch):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": "VTU/Exam/QPDS/CW(1)/2026-2027/870 Date: 22.08.2026",
        },
    )
    hit_870 = {
        "text": (
            "VTU/Exam/QPDS/CW(1)/2026-2027/870 Date: 22.08.2026 "
            "Revised DraftTime Table for Eligible Students of B.E./B.Tech. III - Semester B.E.(2022 Scheme)."
        ),
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "file": "2026-08_timetable_02.pdf",
        "page": 4,
    }
    hit_postpone = {
        "text": "VTU/BGM/2026/101 Date: 01.12.2026: 3rd semester B.E. exams postponed to 15.12.2026.",
        "circular_no": "VTU/BGM/2026/101",
        "date": "2026-12-01",
        "file": "postpone.pdf",
        "page": 1,
    }

    # 1. Correct topic + correct circular_no & date -> supports
    c1 = claim_extractor.extract_claim("VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026 regarding 3rd semester B.E. timetable.")
    assert verifier.verify(c1, [hit_870])["result"] == "supports"

    # 2. Correct topic + wrong circular_no -> not_found
    c2 = claim_extractor.extract_claim("VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/9999 dated 22.08.2026 regarding 3rd semester B.E. timetable.")
    assert verifier.verify(c2, [hit_870])["result"] == "not_found"

    # 3. Correct topic + wrong date -> contradicts
    c3 = claim_extractor.extract_claim("VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 05.09.2026 regarding 3rd semester B.E. timetable.")
    assert verifier.verify(c3, [hit_870])["result"] == "contradicts"

    # 4. Correct topic + wrong circular_no + wrong date -> not_found
    c4 = claim_extractor.extract_claim("VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/9999 dated 05.09.2026 regarding 3rd semester B.E. timetable.")
    assert verifier.verify(c4, [hit_870])["result"] == "not_found"

    # 5. Missing circular_no in evidence when claim asserts circular_no -> not_found
    hit_no_circ = {
        "text": "Date: 22.08.2026 Time Table for B.E. III - Semester examinations.",
        "file": "no_circ.pdf",
        "page": 1,
    }
    assert verifier.verify(c1, [hit_no_circ])["result"] == "not_found"

    # 6. Missing date in evidence when claim asserts new_date -> not_found
    c6 = claim_extractor.extract_claim("VTU circular VTU/BGM/2026/101: 3rd semester B.E. exams postponed to 15.12.2026.")
    hit_no_date = {
        "text": "VTU/BGM/2026/101: 3rd semester B.E. exams postponed; revised date will be notified.",
        "circular_no": "VTU/BGM/2026/101",
        "file": "no_date.pdf",
        "page": 1,
    }
    assert verifier.verify(c6, [hit_no_date])["result"] == "not_found"

    # 7. Conflicting date in evidence -> contradicts
    c7 = claim_extractor.extract_claim("VTU circular VTU/BGM/2026/101: 3rd semester B.E. exams postponed to 20.12.2026.")
    assert verifier.verify(c7, [hit_postpone])["result"] == "contradicts"

    # 8. Unrelated circular with similar subject -> not_found
    c8 = claim_extractor.extract_claim("VTU circular VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 regarding tuition fee refund.")
    hit_781 = {
        "text": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 Sub: Application for obtaining EDDTS documents.",
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "file": "781.pdf",
        "page": 1,
    }
    assert verifier.verify(c8, [hit_781])["result"] == "not_found"

    # 9. Explicit negation -> not_found
    c9 = claim_extractor.extract_claim("VTU circular VTU/BGM/2026/101: 3rd semester B.E. exams are NOT postponed.")
    assert verifier.verify(c9, [hit_postpone])["result"] == "not_found"

    # 10. Insufficient evidence -> not_found
    hit_insuff = {
        "text": "VTU/BGM/2026/101: Proposal for 3rd semester B.E. postponement is pending approval.",
        "circular_no": "VTU/BGM/2026/101",
        "file": "pending.pdf",
        "page": 1,
    }
    assert verifier.verify(c6, [hit_insuff])["result"] == "not_found"


def test_automatic_promotion_deterministic_extraction_and_ungrounded_skip(monkeypatch):
    def _fail_llm(*a, **kw):
        raise AssertionError("chat_json should not be called")

    monkeypatch.setattr(claim_extractor, "chat_json", _fail_llm)
    monkeypatch.setattr(verifier, "chat_json", _fail_llm)

    claim = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026 announces automatic promotion for 3rd semester B.E. students."
    )
    assert claim["event"] == "auto-promotion"
    assert claim["circular_no"] == "VTU/Exam/QPDS/CW(1)/2026-2027/870"

    res = verifier.verify(
        claim,
        [
            {
                "text": "VTU/Exam/QPDS/CW(1)/2026-2027/870 Date: 22.08.2026 Time Table for III Semester B.E. examinations.",
                "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
                "date": "2026-08-22",
                "file": "2026-08_timetable_02.pdf",
                "page": 4,
            }
        ],
    )
    assert res["result"] == "not_found"


def test_unrelated_admin_claim_matching_circular_skips_llm_contradiction_call(monkeypatch):
    def _fail_llm(*a, **kw):
        raise AssertionError("chat_json should not be called for unrelated admin hit")

    monkeypatch.setattr(verifier, "chat_json", _fail_llm)
    claim = {
        "event": "tuition fee refund",
        "exam": None,
        "new_date": None,
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "issuer": "VTU",
        "is_negated": False,
    }
    hit = {
        "text": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 Sub: Obtaining EDDTS and official documents through online application portal.",
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "file": "2026-08_application_04.pdf",
        "page": 1,
    }
    hit_no_event_no_date = {
        "text": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 Principals are informed to bring the contents to the notice of concerned.",
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "file": "2026-08_application_04.pdf",
        "page": 1,
    }
    res = verifier.verify(claim, [hit, hit_no_event_no_date])
    assert res["result"] == "not_found"


def test_synthetic_ocr_and_notice_robustness(monkeypatch):
    """Synthetic robustness suite for OCR spacing/char noise, missing fields, and conflict traps."""
    # 1. Broken words, missing spaces, and OCR 'IlI' Roman numeral in timetable evidence.
    monkeypatch.setattr(verifier, "chat_json", lambda *a, **kw: {"result": "supports", "hit_index": 0})
    claim_tt = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026 regarding 3rd semester B.E. timetable."
    )
    ocr_hit = {
        "text": (
            "VTU/Exam/QPDS/CW(1)/2026-2027/870 Date:22.08.2026 "
            "DraftTimeTable for Eligible Students of B.E./B.Tech. (IlI - Semester) Examinations."
        ),
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "file": "synthetic_ocr_tt.pdf",
        "page": 1,
    }
    assert verifier.verify(claim_tt, [ocr_hit])["result"] == "supports"

    # 2. OCR 'o5-12-2023' vs '12 DEC 2023' issue date contradiction (synthetic 4837-style fixture).
    claim_4837_bad = {
        "event": "Appointment of Ombudsperson",
        "exam": None,
        "new_date": None,
        "circular_no": "VTU/BGM/Aca/SA/Cirs/2023-24/4837",
        "issuer": "VTU",
        "notice_date": "2023-12-05",
        "is_negated": False,
    }
    ocr_4837 = {
        "text": (
            "REF: VTU/BGM/Aca/SA/Cirs/2023-24/4837 DATE: 12 DEC 2023 NOTIFICATION "
            "Sub: Appointment of OMBUDSPERSON. Ref: 2. Hon'ble Vice Chancellor's approval dated o5-12-2023."
        ),
        "circular_no": "VTU/BGM/Aca/SA/Cirs/2023-24/4837",
        "date": "2023-12-12",
        "file": "synthetic_4837.pdf",
        "page": 1,
    }
    assert verifier.verify(claim_4837_bad, [ocr_4837])["result"] == "contradicts"

    # 3. Missing university, date, and circular number with unverified revised date must remain not_found.
    claim_missing = {
        "event": "postponement",
        "exam": "3rd semester",
        "new_date": "2026-12-15",
        "circular_no": None,
        "issuer": None,
        "notice_date": None,
        "is_negated": False,
    }
    assert verifier.verify(claim_missing, [ocr_hit])["result"] == "not_found"

    # 4. Conflicting evidence across multi-page hits blocks support.
    claim_p = {
        "event": "postponement",
        "exam": "3rd semester",
        "new_date": "2026-12-15",
        "circular_no": "VTU/2026/100",
        "issuer": "VTU",
        "is_negated": False,
    }
    multi_page = [
        {"text": "VTU/2026/100: 3rd semester exams postponed to 15.12.2026.", "circular_no": "VTU/2026/100", "file": "m.pdf", "page": 1},
        {"text": "VTU/2026/100: Revised order - 3rd semester postponement withdrawn; exams on 10.12.2026.", "circular_no": "VTU/2026/100", "file": "m.pdf", "page": 2},
    ]
    assert verifier.verify(claim_p, multi_page)["result"] in {"not_found", "contradicts"}


def test_draft_timetable_ocr_variants_and_negative_guards(monkeypatch):
    monkeypatch.setattr(claim_extractor, "chat_json", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("chat_json should not be called")))
    monkeypatch.setattr(verifier, "chat_json", lambda *a, **kw: {"result": "supports", "hit_index": 0})

    ocr_hit = {
        "text": (
            "VTU/Exam/QPDS/CW(1)/2026-2027/870 Date: 22.08.2026 "
            "DraftTime Table for Eligible Students of B.E./B.Tech. (IlI - Semester) B.E.(2022 Scheme) Examinations."
        ),
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "file": "2026-08_timetable_02.pdf",
        "page": 4,
    }

    for phrase in ("timetable", "time table", "DraftTime Table", "DraftTimeTable"):
        c = claim_extractor.extract_claim(
            f"VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026 regarding {phrase} for 3rd semester B.E./B.Tech."
        )
        assert c["event"] == "timetable"
        assert c["circular_no"] == "VTU/Exam/QPDS/CW(1)/2026-2027/870"
        assert c["notice_date"] == "2026-08-22"
        assert verifier.verify(c, [ocr_hit])["result"] == "supports"

    # Negative guards: wrong degree, wrong semester, wrong scheme, wrong date, unrelated circular.
    c_mba = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026 regarding DraftTimeTable for 3rd semester MBA."
    )
    assert verifier.verify(c_mba, [ocr_hit])["result"] == "not_found"

    c_sem8 = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026 regarding DraftTimeTable for 8th semester B.E."
    )
    assert verifier.verify(c_sem8, [ocr_hit])["result"] == "not_found"

    c_scheme = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22.08.2026 regarding DraftTimeTable for 3rd semester B.E. 2018 Scheme."
    )
    assert verifier.verify(c_scheme, [ocr_hit])["result"] == "not_found"

    c_date = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 15.12.2026 regarding DraftTimeTable for 3rd semester B.E."
    )
    assert verifier.verify(c_date, [ocr_hit])["result"] == "contradicts"

    c_other_circ = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/9999 dated 22.08.2026 regarding DraftTimeTable for 3rd semester B.E."
    )
    assert verifier.verify(c_other_circ, [ocr_hit])["result"] == "not_found"


def test_p3_regression_circular_number_boundaries_and_missing(monkeypatch):
    """Category A: exact circular match, wrong circular, missing circular, and similar non-matching circular."""
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": "VTU/Exam/QPDS/CW(1)/2026-2027/870 Date: 22-08-2026 Draft Time Table for B.E./B.Tech. III-Semester 2022 Scheme.",
        },
    )
    claim = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22-08-2026 regarding DraftTime Table of B.E./B.Tech. III-Semester 2022 Scheme examination."
    )
    # 1. Correct circular and topic -> supports
    hit_ok = {
        "text": "VTU/Exam/QPDS/CW(1)/2026-2027/870 Date: 22-08-2026 Draft Time Table for B.E./B.Tech. III-Semester 2022 Scheme.",
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "file": "2026-08_timetable_02.pdf",
        "page": 4,
    }
    assert verifier.verify(claim, [hit_ok])["result"] == "supports"

    # 2. Wrong circular with matching topic -> never supports
    hit_wrong_circ = {
        "text": "VTU/Exam/QPDS/CW(1)/2026-2027/999 Date: 22-08-2026 Draft Time Table for B.E./B.Tech. III-Semester 2022 Scheme.",
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/999",
        "date": "2026-08-22",
        "file": "other.pdf",
        "page": 1,
    }
    assert verifier.verify(claim, [hit_wrong_circ])["result"] != "supports"

    # 3. Missing circular number in evidence -> not_found
    hit_missing_circ = {
        "text": "Date: 22-08-2026 Draft Time Table for B.E./B.Tech. III-Semester 2022 Scheme.",
        "circular_no": None,
        "date": "2026-08-22",
        "file": "nocirc.pdf",
        "page": 1,
    }
    assert verifier.verify(claim, [hit_missing_circ])["result"] == "not_found"

    # 4. Similar circular number (87 vs 870, 781 vs 7810) must not match
    claim_87 = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/87 dated 22-08-2026 regarding DraftTime Table of B.E./B.Tech. III-Semester 2022 Scheme examination."
    )
    assert verifier._circular_matches(claim_87["circular_no"], hit_ok) is False
    assert verifier.verify(claim_87, [hit_ok])["result"] != "supports"

    hit_7810 = {
        "text": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/7810 Date: 10-08-2026 Application for obtaining EDDTS documents.",
        "circular_no": None,
        "date": "2026-08-10",
        "file": "7810.pdf",
        "page": 1,
    }
    assert verifier._circular_matches("VTU/BGM/Reg(E)/PS/Circular/2026-2027/781", hit_7810) is False


def test_p3_regression_date_verification_and_missing_issue_date(monkeypatch):
    """Category B: correct issue date, wrong issue date, missing issue date, conflicting issue date."""
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": "VTU/BGM/Aca/2023-24/4837 dated 12-12-2023 Appointment of Ombudsperson.",
        },
    )
    base_hit = {
        "text": "VTU/BGM/Aca/2023-24/4837 Date: 12-12-2023 Subject: Appointment of Ombudsperson.",
        "circular_no": "VTU/BGM/Aca/2023-24/4837",
        "date": "2023-12-12",
        "file": "4837.pdf",
        "page": 1,
    }
    claim_ok = claim_extractor.extract_claim(
        "VTU circular VTU/BGM/Aca/2023-24/4837 dated 12-12-2023 regarding Appointment of Ombudsperson."
    )
    assert verifier.verify(claim_ok, [base_hit])["result"] == "supports"

    claim_wrong = claim_extractor.extract_claim(
        "VTU circular VTU/BGM/Aca/2023-24/4837 dated 05-12-2023 regarding Appointment of Ombudsperson."
    )
    assert verifier.verify(claim_wrong, [base_hit])["result"] == "contradicts"

    # Conflicting issue date across same-circular evidence -> never supports
    hit_conflicting_date = {
        "text": "VTU/BGM/Aca/2023-24/4837 Date: 15-12-2023 Subject: Appointment of Ombudsperson.",
        "circular_no": "VTU/BGM/Aca/2023-24/4837",
        "date": "2023-12-15",
        "file": "4837_conflict.pdf",
        "page": 1,
    }
    res_conf = verifier.verify(claim_ok, [hit_conflicting_date])
    assert res_conf["result"] == "contradicts"
    res_two_hits_conflict = verifier.verify(claim_ok, [base_hit, hit_conflicting_date])
    assert res_two_hits_conflict["result"] == "contradicts"

    # Missing issue date in evidence when claim asserts notice_date and no new_date -> not_found
    hit_no_date = {
        "text": "VTU/BGM/Aca/2023-24/4837 Subject: Appointment of Ombudsperson.",
        "circular_no": "VTU/BGM/Aca/2023-24/4837",
        "date": None,
        "file": "4837_nodate.pdf",
        "page": 1,
    }
    assert verifier.verify(claim_ok, [hit_no_date])["result"] == "not_found"


def test_p3_regression_degree_semester_scheme_and_missing_exam_details(monkeypatch):
    """Category C: genuine B.E./B.Tech, wrong MBA, wrong semester, wrong scheme, missing exam details."""
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": "B.E.(2022 Scheme) III - Semester Draft Time Table.",
        },
    )
    genuine_hit = {
        "text": (
            "VTU/Exam/QPDS/CW(1)/2026-2027/870 Date: 22-08-2026 "
            "DraftTime Table for B.E./B.Tech. B.E.(2022 Scheme) III - Semester examination."
        ),
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "file": "2026-08_timetable_02.pdf",
        "page": 4,
    }
    c_ok = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22-08-2026 regarding DraftTime Table of B.E./B.Tech. III-Semester 2022 Scheme examination."
    )
    assert verifier.verify(c_ok, [genuine_hit])["result"] == "supports"

    for wrong_msg in (
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22-08-2026 regarding DraftTime Table of MBA III-Semester examination.",
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22-08-2026 regarding DraftTime Table of B.E./B.Tech. VIII-Semester examination.",
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22-08-2026 regarding DraftTime Table of B.E./B.Tech. III-Semester 2018 Scheme examination.",
    ):
        c_wrong = claim_extractor.extract_claim(wrong_msg)
        assert verifier.verify(c_wrong, [genuine_hit])["result"] == "not_found"

    # Missing exam details in evidence -> never supports
    hit_missing_exam = {
        "text": "VTU/Exam/QPDS/CW(1)/2026-2027/870 Date: 22-08-2026 DraftTime Table circular.",
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "file": "2026-08_timetable_02.pdf",
        "page": 1,
    }
    assert verifier.verify(c_ok, [hit_missing_exam])["result"] == "not_found"


def test_p3_regression_issuer_subject_json_extraction_and_grounding(monkeypatch):
    """Categories D, E, F, G: issuer/subject mismatch, JSON retry/timeout/connect, extraction, and top-2 grounding."""
    # D. Issuer & subject
    vtu_hit = {
        "text": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 Date: 10-08-2026 Application for obtaining EDDTS documents.",
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "date": "2026-08-10",
        "file": "2026-08_application_04.pdf",
        "page": 1,
    }
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0, "clause": vtu_hit["text"]},
    )
    c_anna = claim_extractor.extract_claim("Anna University circular dated 10-08-2026 regarding tuition fee refund.")
    assert verifier.verify(c_anna, [vtu_hit])["result"] == "not_found"
    c_unrelated_subj = claim_extractor.extract_claim("VTU circular VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 regarding hostel mess fee waiver.")
    assert verifier.verify(c_unrelated_subj, [vtu_hit])["result"] == "not_found"

    # F. Claim extraction edge cases
    assert claim_extractor.extract_claim("")["event"] is None
    assert claim_extractor.extract_claim("   \n\t ")["event"] is None
    c_plural = claim_extractor.extract_claim("VTU circular dated 10-08-2026 regarding revaluation applications.")
    assert c_plural["event"] == "revaluation"
    c_deg_sem = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22-08-2026 regarding DraftTime Table of B.E./B.Tech. VIII-Semester 2018 Scheme examination."
    )
    assert "B.E./B.Tech." in (c_deg_sem["exam"] or "")
    assert "VIII-Semester" in (c_deg_sem["exam"] or "")
    assert "2018 Scheme" in (c_deg_sem["exam"] or "")
    c_be_det, _ = claim_extractor._extract_claim_deterministic("The 3rd semester exams will be held on 15-12-2026.")
    assert c_be_det["exam"] == "3rd semester"
    c_be_verb = claim_extractor.extract_claim("The 3rd semester exams are postponed and will be held on 15-12-2026.")
    assert c_be_verb["exam"] == "3rd semester"
    c_dateless_non_vtu = claim_extractor.extract_claim("Anna University notice regarding examination fee refund.")
    assert c_dateless_non_vtu["issuer"] == "Anna University"
    assert c_dateless_non_vtu["circular_no"] is None

    # G. Unrelated page & max 2 hits cap
    assert verifier.MAX_VERIFY_HITS == 2
    unrelated_page_hit = {
        "text": "General instructions for all colleges without circular details.",
        "circular_no": None,
        "date": None,
        "file": "2026-08_timetable_02.pdf",
        "page": 2,
    }
    assert verifier.verify(c_deg_sem, [unrelated_page_hit])["result"] == "not_found"

    # Extra F/D/G checks: dated without circular, other degree phrases, same circular unrelated event, max 2 hits cap
    c_no_circ_dated = claim_extractor.extract_claim("VTU notice dated 10-08-2026 regarding tuition fee refund.")
    assert c_no_circ_dated["circular_no"] is None
    assert c_no_circ_dated["notice_date"] == "2026-08-10"
    assert c_no_circ_dated["event"] == "tuition fee refund"
    for deg_msg, expected_frag in (
        ("VTU circular VTU/Exam/2026/10 dated 10-08-2026 regarding MBA exams.", "MBA"),
        ("VTU circular VTU/Exam/2026/10 dated 10-08-2026 regarding M.Tech 2nd sem exams.", "M.Tech"),
        ("VTU circular VTU/Exam/2026/10 dated 10-08-2026 regarding B.Arch exams.", "B.Arch"),
    ):
        cd = claim_extractor.extract_claim(deg_msg)
        assert expected_frag.lower() in (cd["exam"] or "").lower()

    import json as _json
    sent_payload = {}

    def capture_top2(prompt, system_prompt=None):
        sent_payload.update(_json.loads(prompt))
        return {"result": "supports", "hit_index": 0, "clause": vtu_hit["text"]}

    monkeypatch.setattr(verifier, "chat_json", capture_top2)
    many_hits = [{**vtu_hit, "page": i + 1} for i in range(5)]
    c_eddt = claim_extractor.extract_claim(
        "VTU circular VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 dated 10-08-2026 regarding EDDTS documents."
    )
    res_top2 = verifier.verify(c_eddt, many_hits)
    assert res_top2["result"] == "supports"
    assert len(sent_payload["hits"]) <= verifier.MAX_VERIFY_HITS == 2



def test_p3_regression_json_reliability_and_error_handling(monkeypatch):
    """Category E: JSON retry on malformed reply, fail after 2nd malformed, timeout, and connection error."""
    import httpx
    import core.llm as llm_mod

    # 1. Malformed first response followed by valid JSON -> retry count = 1 (2 calls total)
    calls = []

    class _FakeClientRetrySuccess:
        def chat(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                return {"message": {"content": "{not valid json"}}
            return {"message": {"content": '{"result":"not_found","hit_index":null,"clause":null}'}}

    monkeypatch.setattr(llm_mod, "_get_ollama_client", lambda *a, **kw: _FakeClientRetrySuccess())
    out = llm_mod.chat_json(prompt="test prompt", system_prompt="sys")
    assert out == {"result": "not_found", "hit_index": None, "clause": None}
    assert len(calls) == 2

    # 2. Two consecutive malformed responses -> raises LLMResponseError after 1 retry (2 calls total)
    fail_calls = []

    class _FakeClientDoubleMalformed:
        def chat(self, **kwargs):
            fail_calls.append(kwargs)
            return {"message": {"content": "NOT JSON AT ALL"}}

    monkeypatch.setattr(llm_mod, "_get_ollama_client", lambda *a, **kw: _FakeClientDoubleMalformed())
    with pytest.raises(LLMResponseError):
        llm_mod.chat_json(prompt="test prompt", system_prompt="sys")
    assert len(fail_calls) == 2

    # 3. Timeout -> raises LLMConnectionError cleanly
    class _FakeClientTimeout:
        def chat(self, **kwargs):
            raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(llm_mod, "_get_ollama_client", lambda *a, **kw: _FakeClientTimeout())
    with pytest.raises(LLMConnectionError):
        llm_mod.chat_json(prompt="test prompt", system_prompt="sys")

    # 4. Connection failure -> raises LLMConnectionError cleanly
    class _FakeClientConnectError:
        def chat(self, **kwargs):
            raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(llm_mod, "_get_ollama_client", lambda *a, **kw: _FakeClientConnectError())
    with pytest.raises(LLMConnectionError):
        llm_mod.chat_json(prompt="test prompt", system_prompt="sys")



def test_p3_regression_compaction_keeps_matching_ddmmyyyy_table_row():
    """Date-aware segment scoring preserves matching DD/MM/YYYY table rows in >700-char hits."""
    long_ocr_text = (
        "Visvesvaraya Technological University State University of Karnataka Jnana Sangama Belagavi 590018. "
        "Phone: (0831)2498131 Registrar (Evaluation) Fax: (0831)2498184 Ref.No/VTU/Exam/QPDS/CW(1)/2025-2026/77 Date: 08 AUG 2026. "
        "CIRCULAR Sub: Rescheduling of B.E.[2017 Scheme] Examination, June/July 2026. "
        "Due to overlapping some of the subjects of B.E. (2017 Scheme) examination, June/July 2026 are rescheduled. "
        "The details are as here below for kind information of all concerned principals of affiliated colleges and constituent colleges. "
        "Sl. No. Subject code Scheduled Date/Time Rescheduled Date/Time. "
        "17EC46 20/08/2026 21/08/2026 9:30am-12:30pm."
    )
    claim = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2025-2026/77 dated 08-08-2026: "
        "B.E. 2017 Scheme examination scheduled on 20-08-2026 is rescheduled to 21-08-2026."
    )
    kept, omitted = verifier._compact_hit_text_with_meta(long_ocr_text, claim)
    assert "21/08/2026" in kept
    assert omitted is False



def test_p3_defect1_split_header_table_row_and_vii_ocr_grounding(monkeypatch):
    """Defect 1 regression: split same-page header + VIl OCR normalization + negative page/exam bounds."""
    header_chunk = {
        "file": "mock_june_postpone.pdf",
        "page": 1,
        "circular_no": None,
        "date": "2026-05-05",
        "text": (
            "Dr. Ujwal U.J. M.Tech., Ph.D.\n"
            "Sub : Revised Time Table for B.E./B.Tech.VIl Semester Examinations,\n"
            "June/July2026."
        ),
    }
    table_row_chunk = {
        "file": "mock_june_postpone.pdf",
        "page": 1,
        "circular_no": None,
        "date": "2026-05-05",
        "text": (
            "Subject Scheduled Re-Scheduled Date / Time Date / Time "
            "17/06/2026 30/05/2026 1. B**702 2.00pm - 5.00 pm 9.30am-12.30pm"
        ),
    }
    wrong_session_decoy = {
        "file": "mock_oct_timetable.pdf",
        "page": 2,
        "circular_no": None,
        "date": None,
        "text": "B.E. VII-Semester 26-11-2026 Thursday B**702",
    }

    # OCR VIl -> 7 in semester context only
    sems, degs, _ = verifier._extract_exam_profile(header_chunk["text"])
    assert "7" in sems
    assert "ug_eng" in degs

    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": table_row_chunk["text"],
        },
    )

    # 1. Genuine B**702 VII Semester split same-page header + table row (plus decoy in >2 hits) -> supports
    c_ok = claim_extractor.extract_claim(
        "VTU notice: B.E./B.Tech. VII Semester B**702 exam scheduled on 17-06-2026 is rescheduled to 30-05-2026."
    )
    res_ok = verifier.verify(c_ok, [table_row_chunk, wrong_session_decoy, header_chunk])
    assert res_ok["result"] == "supports"
    assert res_ok["file"] == "mock_june_postpone.pdf"
    assert res_ok["page"] == 1

    # 2. MBA claim against B.E./B.Tech. evidence -> not_found
    c_mba = claim_extractor.extract_claim(
        "VTU notice: MBA VII Semester exam scheduled on 17-06-2026 is rescheduled to 30-05-2026."
    )
    assert verifier.verify(c_mba, [table_row_chunk, header_chunk])["result"] == "not_found"

    # 3. VIII Semester claim against III-VII Semester evidence -> not_found
    hit_iii_vii = {
        "file": "mock_870.pdf",
        "page": 4,
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "text": (
            "VTU/Exam/QPDS/CW(1)/2026-2027/870 Date: 22-08-2026 "
            "Draft Time Table B.E./B.Tech. III - Semester IV-Semester V-Semester VI-Semester VII-Semester"
        ),
    }
    c_viii = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22-08-2026 regarding DraftTime Table of B.E./B.Tech. VIII-Semester examination."
    )
    assert verifier.verify(c_viii, [hit_iii_vii])["result"] == "not_found"

    # 4. Header on an unrelated page (page 2) must NOT ground page 1 table row -> not_found
    header_other_page = dict(header_chunk, page=2)
    assert verifier.verify(c_ok, [table_row_chunk, header_other_page])["result"] == "not_found"


def test_p3_defect2_ocr_spaced_issue_date_ref_separation_and_870_verdicts(monkeypatch):
    """Defect 2 regression: 2 2 AUG 2026, Ref date isolation, fake auto-promotion Unverified, wrong date Contradicted, genuine Verified."""
    ocr_870_p1_text = (
        "Visvesvaraya Technological University\n"
        "Ref.No/VTU/Exam/QPDS/CW(1)/2026-2027/870 Date: 2 2 AUG 2026 CIRCULAR\n"
        "Sub:Revised Draft Time Table for Eligible Students- SUMMER/MAKEUP Examination, June/July 2026 -reg.\n"
        "Ref: 1) VTU/BGM/MakeUpExam/1044/2026/2625,dt.21/8/2026. "
        "2)VTU/Exam/QPDS/CW(1)/2026-2027/736,dt.04/08/2026. "
        "3)VTU/Exam/QPDS/CW(1)/2026-2027/818,dt.08/08/2026.\n"
        "CIRCULAR Note: The Draft Time Tables published vide Reference No.2 and 3 stands cancelled."
    )

    # 1 & 2. Spaced header date extracted; Ref: dates excluded
    extracted_pub = claim_extractor._extract_explicit_issue_dates(ocr_870_p1_text)
    assert extracted_pub == ["2026-08-22"]

    hit_870_p1 = {
        "file": "2026-08_timetable_02.pdf",
        "page": 1,
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "text": ocr_870_p1_text,
    }
    hit_870_p4 = {
        "file": "2026-08_timetable_02.pdf",
        "page": 4,
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "text": (
            "VTU/Exam/QPDS/CW(1)/2026-2027/870 Revised DraftTime Table for Eligible Students of "
            "B.E./B.Tech., Summer / Makeup Examinations, June/July 2026 B.E.(2022 Scheme) III - Semester"
        ),
    }

    # 3. Correct Circular 870 + correct issue date + fabricated auto-promotion -> not_found (Unverified)
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "contradicts", "hit_index": 0, "clause": ocr_870_p1_text[:80]},
    )
    c_auto = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22-08-2026: all semester students are granted automatic promotion without examination."
    )
    assert verifier.verify(c_auto, [hit_870_p1, hit_870_p4])["result"] == "not_found"

    # 4. Correct Circular 870 with genuinely incorrect issue date -> contradicts (Contradicted)
    c_wrong_date = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 25-08-2026 regarding DraftTime Table of B.E./B.Tech. III-Semester examination."
    )
    assert verifier.verify(c_wrong_date, [hit_870_p1, hit_870_p4])["result"] == "contradicts"

    # 5. Genuine Circular 870 timetable claim -> supports (Verified)
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": hit_870_p4["text"],
        },
    )
    c_genuine = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22-08-2026 regarding DraftTime Table of B.E./B.Tech. III-Semester examination."
    )
    assert verifier.verify(c_genuine, [hit_870_p4, hit_870_p1])["result"] == "supports"



def test_p3_fix1_freeform_no_hallucinated_year_or_generic_issuer(monkeypatch):
    """Partial date '18 Dec' must not invent a year and generic 'university' issuer must be rejected."""
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: {
            "event": "postponement",
            "exam": "5th sem",
            "old_date": None,
            "new_date": "2023-12-18",
            "circular_no": None,
            "issuer": "university",
        },
    )
    msg = "The university might have pushed the 5th sem supplementary exam to 18 Dec."
    claim = claim_extractor.extract_claim(msg)

    assert claim is not None
    assert claim["new_date"] is None
    assert claim["issuer"] is None
    assert claim["event"] == "possible postponement"
    assert "supplementary" in (claim["exam"] or "").lower()


def test_p3_fix1_hedged_might_have_pushed_rejected_by_verifier(monkeypatch):
    """Hedged free-form phrasing ('might have pushed') must not verify as a confirmed date change."""
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: {
            "event": "postponement",
            "exam": "5th sem supplementary",
            "old_date": None,
            "new_date": "2026-12-18",
            "circular_no": None,
            "issuer": "university",
        },
    )
    claim = claim_extractor.extract_claim(
        "The university might have pushed the 5th sem supplementary exam to 18 Dec."
    )
    assert claim is not None
    assert claim["event"].startswith("possible ")
    assert claim["new_date"] is None

    llm_calls = []
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: llm_calls.append(1) or {"result": "supports", "hit_index": 0, "clause": "postponed"},
    )
    hit = {
        "file": "2026-06_postponement_changed_02.pdf",
        "page": 1,
        "circular_no": "VTU/BGM/Reg(E)/PS/2026-2027/101",
        "date": "2026-06-01",
        "text": "5th sem supplementary exam postponed to 18-12-2026.",
    }
    res = verifier.verify(claim, [hit])
    assert res["result"] == "not_found"


def test_p3_fix2_url_text_ignored_for_fee_claim_zero_llm_calls(monkeypatch):
    """URL slug 'online-fee-payment-2' must not ground a tuition fee refund claim or trigger LLM calls."""
    llm_calls = []
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: llm_calls.append(1) or {"result": "supports", "hit_index": 0, "clause": "fee"},
    )
    claim = {
        "event": "tuition fee refund application",
        "exam": None,
        "old_date": None,
        "new_date": None,
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "issuer": "VTU",
    }
    hit_781_with_url = {
        "file": "2026-08_application_04.pdf",
        "page": 1,
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "date": "2026-08-18",
        "text": (
            "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 Date: 18-08-2026. "
            "Applications for EDDTS may be obtained through the portal "
            "https://vtu.ac.in/en/online-fee-payment-2/ before the last date."
        ),
    }
    res = verifier.verify(claim, [hit_781_with_url])
    assert res["result"] == "not_found"
    assert len(llm_calls) == 0


def test_p3_fix2_genuine_fee_text_outside_url_still_grounds(monkeypatch):
    """Genuine fee-related document text outside URLs must still ground normally."""
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": "Tuition fee refund applications may be submitted before 25-08-2026.",
        },
    )
    claim = {
        "event": "tuition fee refund application",
        "exam": None,
        "old_date": None,
        "new_date": None,
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/999",
        "issuer": "VTU",
    }
    hit_genuine_fee = {
        "file": "2026-08_fee_refund.pdf",
        "page": 1,
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/999",
        "date": "2026-08-18",
        "text": (
            "VTU/BGM/Reg(E)/PS/Circular/2026-2027/999 Date: 18-08-2026. "
            "Tuition fee refund applications may be submitted before 25-08-2026 "
            "via https://vtu.ac.in/en/online-fee-payment-2/."
        ),
    }
    res = verifier.verify(claim, [hit_genuine_fee])
    assert res["result"] == "supports"


def test_p3_fix3_warmup_model_parameters_success_failure_and_verdict_invariance(monkeypatch):
    """Verify warmup_model() parameters, success/failure handling, and that it does not alter verdicts."""
    calls = []

    class _FakeClient:
        def chat(self, **kwargs):
            calls.append(kwargs)
            return {"message": {"content": ""}}

    llm._CLIENT_CACHE.clear()
    monkeypatch.setattr(ollama, "Client", lambda host=None, timeout=None: _FakeClient())
    ok = llm.warmup_model(model="qwen2.5:3b-instruct", num_ctx=1024, keep_alive="10m")
    assert ok is True
    assert len(calls) == 1
    assert calls[0]["model"] == "qwen2.5:3b-instruct"
    assert calls[0]["messages"] == []
    assert calls[0]["keep_alive"] == "10m"
    assert calls[0]["options"] == {"num_ctx": 1024}

    class _FailingClient:
        def chat(self, **kwargs):
            raise RuntimeError("ollama unavailable")

    llm._CLIENT_CACHE.clear()
    monkeypatch.setattr(ollama, "Client", lambda host=None, timeout=None: _FailingClient())
    assert llm.warmup_model(model="qwen2.5:3b-instruct") is False

    # Warmup must not alter deterministic claim extraction or verification results
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": "DraftTime Table for Eligible Students of B.E./B.Tech. III - Semester",
        },
    )
    notice = (
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22-08-2026 "
        "regarding DraftTime Table of B.E./B.Tech. III-Semester examination."
    )
    claim_before = claim_extractor.extract_claim(notice)
    hit = {
        "file": "2026-08_timetable_02.pdf",
        "page": 4,
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "text": (
            "VTU/Exam/QPDS/CW(1)/2026-2027/870 Date: 22-08-2026 "
            "DraftTime Table for Eligible Students of B.E./B.Tech. III - Semester"
        ),
    }
    res_before = verifier.verify(claim_before, [hit])

    llm._CLIENT_CACHE.clear()
    monkeypatch.setattr(ollama, "Client", lambda host=None, timeout=None: _FakeClient())
    assert llm.warmup_model(model="qwen2.5:3b-instruct") is True

    claim_after = claim_extractor.extract_claim(notice)
    res_after = verifier.verify(claim_after, [hit])
    assert claim_before == claim_after
    assert res_before["result"] == res_after["result"] == "supports"



def test_p3_eddts_full_expansion_and_abbreviation_with_same_page_chunks(monkeypatch):
    """Both full EDDTS expansion and short 'through EDDTS' phrasing must ground against Circular 781."""
    hit_781_header = {
        "file": "2026-08_application_04.pdf",
        "page": 1,
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "date": None,
        "text": (
            "Visvesvaraya Technological University Belagavi "
            "Ref. No.VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 Date: 10 AUG 2026 "
            "CIRCULAR Sub:Application for various documents issued from ExaminationSection-reg.."
        ),
    }
    hit_781_body = {
        "file": "2026-08_application_04.pdf",
        "page": 1,
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "date": None,
        "text": (
            "Withreference to the above, it has alreadybeennotified that the following documents "
            "may be obtained through ElectronicDocument Delivery and Tracking System(eddts portal) "
            "1)ApplicationfortheIssue of OfficialTranscripts(OT)"
        ),
    }

    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "supports",
            "hit_index": 0,
            "clause": hit_781_header["text"],
        },
    )

    msg_full = (
        "VTU circular VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 regarding obtaining "
        "official transcripts through Electronic Document Delivery and Tracking System (EDDTS)."
    )
    msg_short = (
        "VTU circular VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 regarding obtaining "
        "official transcripts through EDDTS."
    )

    res_full = verifier.verify(claim_extractor.extract_claim(msg_full), [hit_781_header, hit_781_body])
    res_short = verifier.verify(claim_extractor.extract_claim(msg_short), [hit_781_header, hit_781_body])

    assert res_full["result"] == "supports"
    assert res_short["result"] == "supports"
    assert res_short["file"] == "2026-08_application_04.pdf"


def test_p3_eddts_abbreviation_matches_full_official_expansion_without_acronym(monkeypatch):
    """EDDTS abbreviation matches official evidence containing the full expansion even without 'EDDTS'."""
    hit_expansion_only = {
        "file": "2026-08_application_04.pdf",
        "page": 1,
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "date": None,
        "text": (
            "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 CIRCULAR "
            "Applications for official transcripts may be obtained through "
            "Electronic Document Delivery and Tracking System."
        ),
    }
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0, "clause": hit_expansion_only["text"]},
    )
    claim = claim_extractor.extract_claim(
        "VTU circular VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 regarding obtaining official transcripts through EDDTS."
    )
    res = verifier.verify(claim, [hit_expansion_only])
    assert res["result"] == "supports"


def test_p3_eddts_abbreviation_rejected_when_evidence_unrelated_or_insufficient(monkeypatch):
    """EDDTS abbreviation must remain not_found when evidence is unrelated or lacks EDDTS/expansion."""
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0, "clause": "Application for revaluation."},
    )
    claim = claim_extractor.extract_claim(
        "VTU circular VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 regarding obtaining official transcripts through EDDTS."
    )
    unrelated_hit = {
        "file": "2026-06_application_03.pdf",
        "page": 1,
        "circular_no": "VTU/BGM/Reg(E)/PS/June-July 26/2025-2026/335",
        "date": "2026-06-03",
        "text": "VTU Circular VTU/BGM/Reg(E)/PS/June-July 26/2025-2026/335 Schedule of events for examination.",
    }
    insufficient_same_circ = {
        "file": "2026-08_application_04.pdf",
        "page": 1,
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "date": None,
        "text": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 CIRCULAR Sub: Application for various documents.",
    }
    assert verifier.verify(claim, [unrelated_hit])["result"] == "not_found"
    assert verifier.verify(claim, [insufficient_same_circ])["result"] == "not_found"



def test_p3_audit_university_of_issuer_and_vtu_rejection(monkeypatch):
    """'University of <Name>' issuer must be extracted deterministically and rejected against VTU hits."""
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("LLM should not be called")),
    )
    claim = claim_extractor.extract_claim(
        "University of Mysore circular dated 15-08-2026 regarding exam fee refund."
    )
    assert claim["issuer"] == "University of Mysore"
    assert claim["notice_date"] == "2026-08-15"

    vtu_hit = {
        "file": "2026-08_application_04.pdf",
        "page": 1,
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "date": "2026-08-10",
        "text": "Visvesvaraya Technological University Belagavi exam fee refund circular.",
    }
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("LLM should not be called")),
    )
    res = verifier.verify(claim, [vtu_hit])
    assert res["result"] == "not_found"


def test_p3_audit_long_regarding_subject_not_truncated(monkeypatch):
    """Long 'regarding' subjects (>90 chars) must preserve trailing acronyms like '(EDDTS)'."""
    monkeypatch.setattr(
        claim_extractor,
        "chat_json",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("LLM should not be called")),
    )
    msg = (
        "VTU circular VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 regarding "
        "obtaining official transcripts through Electronic Document Delivery and Tracking System (EDDTS)."
    )
    claim = claim_extractor.extract_claim(msg)
    assert claim["event"] == (
        "obtaining official transcripts through Electronic Document Delivery and Tracking System (EDDTS)"
    )


def test_p3_audit_compaction_preserves_long_relevant_first_segment():
    """Long relevant first segments (>95 chars) must not be chopped at 95 chars and flagged omitted."""
    long_body = (
        "With reference to the above, it has already been notified on the University official website "
        "that the following documents may be obtained through Electronic Document Delivery and Tracking "
        "System (EDDTS portal) 1) Application for Official Transcripts (OT) "
        + " ".join(f"{i}) Additional item for document verification processing." for i in range(2, 12))
    )
    claim = {
        "event": "obtaining official transcripts through Electronic Document Delivery and Tracking System (EDDTS)",
        "exam": None,
        "new_date": None,
        "circular_no": "VTU/BGM/Reg(E)/PS/Circular/2026-2027/781",
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
    }
    compacted, omitted = verifier._compact_hit_text_with_meta(long_body, claim)
    assert omitted is False
    assert "Electronic Document Delivery and Tracking System (EDDTS portal)" in compacted


def test_p3_4837_prompt_compaction_preserves_evidence_and_rejects_false_claims(monkeypatch):
    """Prompt compaction must strip OCR/letterhead noise without weakening 4837 grounding."""
    raw = (
        "Azadi teaoggdamitMahotsar 9gαo VISVESVARAYA TECHNOLOGICAL UNIVERSITY "
        "(State University of Government of Karnataka) Belagavi-S90018 Phone: 0831-2498100 "
        "REF: VTU/BGM/Aca/SA/Cirs/2023-24/4837 DATE: 12 DEC 2023 "
        "Sub: Appointment of OMBUDSPERSON of VTU, Belagavi."
    )
    cleaned = verifier._clean_prompt_text(raw)
    assert "Azadi" not in cleaned
    assert "2498100" not in cleaned
    assert "VTU/BGM/Aca/SA/Cirs/2023-24/4837" in cleaned
    assert "Appointment of OMBUDSPERSON" in cleaned

    # Unrelated/wrong-date claim citing 4837 must still be rejected (no false VERIFIED)
    hit_4837 = {
        "file": "4837.pdf",
        "page": 1,
        "circular_no": "VTU/BGM/Aca/SA/Cirs/2023-24/4837",
        "date": "2023-12-12",
        "text": raw,
    }
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0, "clause": raw},
    )
    fake_claim = claim_extractor.extract_claim(
        "VTU circular VTU/BGM/Aca/SA/Cirs/2023-24/4837 dated 12-12-2023 regarding tuition fee refund."
    )
    assert verifier.verify(fake_claim, [hit_4837])["result"] == "not_found"


def test_p3_870_reference_cancellation_note_not_treated_as_contradiction(monkeypatch):
    """Reference-cancellation note on 870 page 1 must not contradict a 15.12.2026 postponement claim."""
    hit_870_p1 = {
        "file": "2026-08_timetable_02.pdf",
        "page": 1,
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "text": (
            "VTU/Exam/QPDS/CW(1)/2026-2027/870 Date: 22 AUG 2026 "
            "Note:The Draft Time Tables published vide Reference No.2 and 3 stands cancelled."
        ),
    }
    claim = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 originally scheduled for 22.08.2026 are postponed to 15.12.2026."
    )
    assert verifier._hit_contradicts_claim(claim, hit_870_p1) is None

    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {
            "result": "contradicts",
            "hit_index": 0,
            "clause": "Note:The Draft Time Tables published vide Reference No.2 and 3 stands cancelled.",
        },
    )
    res = verifier.verify(claim, [hit_870_p1])
    assert res["result"] == "not_found"


def test_p3_genuine_same_circular_cancellation_and_date_contradiction_still_work(monkeypatch):
    """Genuine same-circular cancellation and genuine date contradictions must still return contradicts."""
    claim = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 originally scheduled for 22.08.2026 are postponed to 15.12.2026."
    )
    hit_genuine_cancel = {
        "file": "2026-08_timetable_02.pdf",
        "page": 1,
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "text": (
            "VTU/Exam/QPDS/CW(1)/2026-2027/870 Date: 22 AUG 2026 "
            "The postponement of examinations stands cancelled and exams will be held as scheduled."
        ),
    }
    res_cancel = verifier.verify(claim, [hit_genuine_cancel])
    assert res_cancel["result"] == "contradicts"

    # Genuine date contradiction on revised date
    hit_date_conflict = {
        "file": "2026-08_timetable_02.pdf",
        "page": 1,
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "text": (
            "VTU/Exam/QPDS/CW(1)/2026-2027/870 Date: 22 AUG 2026 "
            "Examinations originally scheduled on 22-08-2026 are rescheduled to 10-09-2026."
        ),
    }
    res_date = verifier.verify(claim, [hit_date_conflict])
    assert res_date["result"] == "contradicts"


def test_p3_870_postponement_to_15_12_2026_contradicted_by_page4_timetable():
    """Claimed 15.12.2026 postponement under Circular 870 must be contradicted by page-4 timetable dates, not page-1 header."""
    hit_870_p1 = {
        "file": "2026-08_timetable_02.pdf",
        "page": 1,
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "text": (
            "VTU/Exam/QPDS/CW(1)/2026-2027/870 "
            "2 2 AUG 2026 CIRCULAR Sub:Revised Draft Time Table for Eligible Students- SUMMER/MAKEUP Examination, June/July 2026 -reg."
        ),
    }
    hit_870_p4 = {
        "file": "2026-08_timetable_02.pdf",
        "page": 4,
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "text": (
            "VTU/Exam/QPDS/CW(1)/2026-2027/870 Revised DraftTime Table for Eligible Students of "
            "B.E./B.Tech., Summer / Makeup Examinations, June/July 2026 B.E.(2022 Scheme) III - Semester "
            "16-09-2026,Wednesday BBOK407 17-09-2026,Thursday B**302 12-10-2026,Monday B**405"
        ),
    }
    claim = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 originally scheduled for 22.08.2026 are postponed to 15.12.2026."
    )
    res = verifier.verify(claim, [hit_870_p1, hit_870_p4])
    assert res["result"] == "contradicts"
    assert res["file"] == "2026-08_timetable_02.pdf"
    assert res["page"] == 4
    assert "16-09-2026" in (res["clause"] or "")


def test_p3_870_wrong_issue_date_prefers_page1_issue_date_over_page4_timetable():
    """Wrong Circular 870 issue date must cite page-1 explicit issue date, not page-4 timetable."""
    hit_870_p4 = {
        "file": "2026-08_timetable_02.pdf",
        "page": 4,
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "text": (
            "VTU/Exam/QPDS/CW(1)/2026-2027/870 Revised DraftTime Table for Eligible Students of "
            "B.E./B.Tech., Summer / Makeup Examinations, June/July 2026 B.E.(2022 Scheme) III - Semester "
            "16-09-2026,Wednesday BBOK407"
        ),
    }
    hit_870_p1 = {
        "file": "2026-08_timetable_02.pdf",
        "page": 1,
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "text": (
            "VTU/Exam/QPDS/CW(1)/2026-2027/870 Date: 2 2 AUG 2026 "
            "CIRCULAR Sub:Revised Draft Time Table for Eligible Students- SUMMER/MAKEUP Examination, June/July 2026 -reg."
        ),
    }
    claim = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 25-08-2026 regarding DraftTime Table of B.E./B.Tech. III-Semester examination."
    )
    res = verifier.verify(claim, [hit_870_p4, hit_870_p1])
    assert res["result"] == "contradicts"
    assert res["file"] == "2026-08_timetable_02.pdf"
    assert res["page"] == 1
    assert "2 2 AUG 2026" in (res["clause"] or "")


def test_p3_870_unknown_metadata_provenance_returns_not_found(monkeypatch):
    """When page 1 is absent and hit lacks verified circular_no provenance, return not_found."""
    hit_unknown_prov = {
        "file": "2026-08_timetable_02.pdf",
        "page": 4,
        "circular_no": None,
        "date": "2026-08-22",
        "text": (
            "Revised DraftTime Table for Eligible Students of B.E./B.Tech., "
            "Summer / Makeup Examinations, June/July 2026 B.E.(2022 Scheme) III - Semester "
            "16-09-2026,Wednesday BBOK407"
        ),
    }
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "not_found", "hit_index": None},
    )
    claim = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 25-08-2026 regarding DraftTime Table of B.E./B.Tech. III-Semester examination."
    )
    res = verifier.verify(claim, [hit_unknown_prov])
    assert res["result"] == "not_found"


def test_diagnostic_logs_explicit_page_text_and_five_key_contract(caplog):
    """Diagnostic logs record explicit_page_text provenance without altering the 5-key contract."""
    import logging

    claim = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 25-08-2026 regarding DraftTime Table of B.E./B.Tech. III-Semester examination."
    )
    hit_page1 = {
        "file": "2026-08_timetable_02.pdf",
        "page": 1,
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "text": "Date: 22-08-2026 CIRCULAR Sub: Revised Draft Time Table for B.E./B.Tech. III-Semester examination.",
    }
    with caplog.at_level(logging.INFO, logger="core.verifier"):
        res = verifier.verify(claim, [hit_page1])

    assert res["result"] == "contradicts"
    assert set(res.keys()) == {"result", "circular_no", "file", "page", "clause"}
    msgs = [r.getMessage() for r in caplog.records if "[P3 VERIFY]" in r.getMessage()]
    assert any("outcome=contradicts" in m and "source=explicit_page_text" in m for m in msgs)
    assert not any("Revised Draft Time Table" in m for m in msgs)


def test_diagnostic_logs_verified_circular_metadata(caplog):
    """Diagnostic logs record verified_circular_metadata when metadata provenance is established."""
    import logging

    claim = claim_extractor.extract_claim(
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 25-08-2026 regarding DraftTime Table of B.E./B.Tech. III-Semester examination."
    )
    hit_meta = {
        "file": "2026-08_timetable_02.pdf",
        "page": 4,
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "text": "B.E./B.Tech. III-Semester Draft Time Table.",
    }
    with caplog.at_level(logging.INFO, logger="core.verifier"):
        res = verifier.verify(claim, [hit_meta])

    assert res["result"] == "contradicts"
    assert set(res.keys()) == {"result", "circular_no", "file", "page", "clause"}
    msgs = [r.getMessage() for r in caplog.records if "[P3 VERIFY]" in r.getMessage()]
    assert any("outcome=contradicts" in m and "source=verified_circular_metadata" in m for m in msgs)


def test_diagnostic_logs_negated_and_unsupported(caplog, monkeypatch):
    """Diagnostic logs record negated_claim and ambiguous_or_unsupported reasons."""
    import logging

    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "not_found", "hit_index": None},
    )
    with caplog.at_level(logging.INFO, logger="core.verifier"):
        res_neg = verifier.verify(
            {"event": "postponement", "is_negated": True},
            [{"file": "a.pdf", "page": 1, "text": "postponed"}],
        )
        res_unsup = verifier.verify(
            {"event": "refund", "circular_no": "VTU/2026/999"},
            [{"file": "a.pdf", "page": 1, "circular_no": "VTU/2026/111", "text": "unrelated notice"}],
        )

    assert res_neg["result"] == "not_found"
    assert res_unsup["result"] == "not_found"
    msgs = [r.getMessage() for r in caplog.records if "[P3 VERIFY]" in r.getMessage()]
    assert any("reason=negated_claim" in m for m in msgs)
    assert any("reason=ambiguous_or_unsupported" in m for m in msgs)




def test_bdesign_timetable_cannot_contradict_all_ug_academic_calendar():
    claim = {
        "event": "revised",
        "exam": "I Semester of all UG programmes",
        "new_date": "2027-01-09",
        "circular_no": None,
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
        "raw_text": (
            "VTU has revised the last working day of the I Semester of all UG "
            "programmes for the academic year 2026-27 to 9 January 2027."
        ),
    }
    hit = {
        "text": (
            "Visvesvaraya Technological University, Belagavi Draft TimeTable for "
            "Eligible Students of B.Design.(Interior) [2026 Scheme - I Sem] "
            "Examinations, Dec.2026/Jan.2027"
        ),
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/1361",
        "date": "2026-11-18",
        "file": "2026-11_timetable_01.pdf",
        "page": 6,
    }
    assert verifier._is_contradiction_grounded(claim, hit, hit["text"]) is False


def test_genuine_academic_calendar_contradiction_still_grounded():
    claim = {
        "event": "revised",
        "exam": "I Semester of all UG programmes",
        "new_date": "2027-01-09",
        "circular_no": None,
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
        "raw_text": (
            "VTU has revised the last working day of the I Semester of all UG "
            "programmes for the academic year 2026-27 to 9 January 2027."
        ),
    }
    hit = {
        "text": (
            "VISVESVARAYA TECHNOLOGICAL UNIVERSITY "
            "Subject: Revised-Tentative Academic Calendar for the I Semester of "
            "all UG Programmes of VTU - Reg. "
            "Last Working Day of the Semester 01.01.2027"
        ),
        "circular_no": "VTU/BGM/BoS/1st sem AC/2026-27/2465",
        "date": "2026-08-17",
        "file": "2465-1st-Sem-UG-Academic-Calendar-2026-27-1-2.pdf",
        "page": 1,
    }
    assert (
        verifier._is_contradiction_grounded(
            claim, hit, "Last Working Day of the Semester 01.01.2027"
        )
        is True
    )


def test_extract_claim_extracts_numeric_labeled_circular_no_5260():
    msg = (
        "VTU has issued a notification dated 14-12-2026 regarding the revision of the "
        "subject code for Mathematical Concepts for Aerospace Engineering (MAS) in the "
        "First Semester M.Tech programme. Students of First Semester M.Tech Aerospace "
        "Engineering are instructed to follow the revised subject code as per the "
        "official VTU circular No. 5260."
    )
    claim = claim_extractor.extract_claim(msg)
    assert claim["circular_no"] == "5260"
    assert claim["notice_date"] == "2026-12-14"
    assert claim["issuer"] == "VTU"


def test_circular_77_postponement_to_21_08_2026_supports(monkeypatch):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "supports", "hit_index": 0},
    )
    claim = {
        "event": "postponement",
        "exam": None,
        "new_date": "2026-08-21",
        "circular_no": "VTU/Exam/QPDS/CW(1)/2025-2026/77",
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
        "raw_text": "VTU Notification: Exams under VTU/Exam/QPDS/CW(1)/2025-2026/77 postponed to 21.08.2026",
    }
    hits = [
        {
            "file": "2026-08_postponement_changed_01.pdf",
            "page": 1,
            "circular_no": "VTU/Exam/QPDS/CW(1)/2025-2026/77",
            "date": "2026-08-08",
            "text": (
                "Ref.No/VTU/Exam/QPDS/CW(1)/2025-2026/77\nDate: 8 AUG 2026\nCIRCULAR\n"
                "Sub:Rescheduling of B.E.[2017 Scheme]Examination,June/July 2026.\n"
                "S1.\nSubject\nScheduled\nRescheduled\nNo.\ncode\nDate/Time\nDate/Time\n"
                "20/08/2026\n21/08/2026\n17EC46\n1\n9:30am-12:30pm\n9:30am-12:30pm"
            ),
        }
    ]
    res = verifier.verify(claim, hits)
    assert res["result"] == "supports"
    assert res["circular_no"] == "VTU/Exam/QPDS/CW(1)/2025-2026/77"
    assert res["file"] == "2026-08_postponement_changed_01.pdf"
    assert res["page"] == 1


def test_circular_77_conflicting_date_does_not_support():
    claim = {
        "event": "postponement",
        "exam": None,
        "new_date": "2026-08-25",
        "circular_no": "VTU/Exam/QPDS/CW(1)/2025-2026/77",
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
        "raw_text": "VTU Notification: Exams under VTU/Exam/QPDS/CW(1)/2025-2026/77 postponed to 25.08.2026",
    }
    hits = [
        {
            "file": "2026-08_postponement_changed_01.pdf",
            "page": 1,
            "circular_no": "VTU/Exam/QPDS/CW(1)/2025-2026/77",
            "date": "2026-08-08",
            "text": (
                "Ref.No/VTU/Exam/QPDS/CW(1)/2025-2026/77\nDate: 8 AUG 2026\nCIRCULAR\n"
                "Sub:Rescheduling of B.E.[2017 Scheme]Examination,June/July 2026.\n"
                "S1.\nSubject\nScheduled\nRescheduled\nNo.\ncode\nDate/Time\nDate/Time\n"
                "20/08/2026\n21/08/2026\n17EC46\n1\n9:30am-12:30pm\n9:30am-12:30pm"
            ),
        }
    ]
    assert verifier._try_deterministic_support(claim, hits) is None


def test_find_publication_date_clause_handles_ocr_newline_and_digit_spaces():
    assert (
        verifier._find_publication_date_clause("REF: 52G\nDATE:\n1 0 DEC 2026\nCIRCULAR", "2026-12-10")
        == "DATE: 1 0 DEC 2026"
    )
    assert (
        verifier._find_publication_date_clause("DATE: 1 0 DEC 2026", "2026-12-10")
        == "DATE: 1 0 DEC 2026"
    )
    assert (
        verifier._find_publication_date_clause("DATE: 10 DEC 2026", "2026-12-10")
        == "DATE: 10 DEC 2026"
    )


def test_circular_5260_claimed_date_14_12_2026_contradicts():
    claim = {
        "event": "revision of subject code",
        "exam": "First Semester M.Tech",
        "new_date": None,
        "circular_no": "5260",
        "issuer": "VTU",
        "notice_date": "2026-12-14",
        "is_negated": False,
        "raw_text": "VTU notification dated 14-12-2026 Circular No. 5260",
    }
    hits = [
        {
            "file": "5260-Revision-Subject-Code-_E2_80_93MAS-I-Sem-MTech-5.pdf",
            "page": 1,
            "circular_no": None,
            "date": None,
            "text": "REF:VTU/BGM/CIR/010/2026/52G\nDATE:\n1 0 DEC 2026\nCIRCULAR\nSubject: Revision of Subject Code",
        }
    ]
    res = verifier.verify(claim, hits)
    assert res["result"] == "contradicts"
    assert res["file"] == "5260-Revision-Subject-Code-_E2_80_93MAS-I-Sem-MTech-5.pdf"
    assert res["page"] == 1
    assert res["clause"] == "DATE: 1 0 DEC 2026"


def test_verifier_circular_5260_post_llm_support_and_wrong_code_rejection(monkeypatch):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda prompt, system_prompt=None: {"result": "not_found"},
    )
    hit = {
        "file": "5260-Revision-Subject-Code-_E2_80_93MAS-I-Sem-MTech-5.pdf",
        "page": 1,
        "circular_no": "VTU/BGM/CIR/010/2026/52G",
        "date": "2026-12-10",
        "text": (
            "VISVESVARAYA TECHNOLOGICAL UNIVERSITY, BELAGAVI\n"
            "REF:VTU/BGM/CIR/010/2026/52G\n"
            "DATE:\n1 0 DEC 2026\n"
            "Sub: Revision of Subject Code for Mathematical Concepts for Aerospace Engineering (MAS) "
            "in the First Semester M.Tech programme.\n"
            "Old Subject Code: 1MMAT101\n"
            "Revised Subject Code: 1MMAS101\n"
        ),
    }
    valid_claim = {
        "event": "revision",
        "exam": "First Semester M.Tech",
        "circular_no": "5260",
        "notice_date": "2026-12-10",
        "issuer": "VTU",
        "is_negated": False,
        "raw_text": (
            "VTU has issued a notification dated 10-12-2026 regarding the revision of the subject code "
            "for Mathematical Concepts for Aerospace Engineering (MAS) to 1MMAS101 as per Circular No. 5260."
        ),
    }
    res_ok = verifier.verify(valid_claim, [hit])
    assert res_ok["result"] == "supports"
    assert res_ok["file"] == "5260-Revision-Subject-Code-_E2_80_93MAS-I-Sem-MTech-5.pdf"
    assert res_ok["page"] == 1

    wrong_code_claim = dict(valid_claim)
    wrong_code_claim["raw_text"] = (
        "VTU has issued a notification dated 10-12-2026 regarding the revision of the subject code "
        "for Mathematical Concepts for Aerospace Engineering (MAS) to 1MMAS999 as per Circular No. 5260."
    )
    res_bad = verifier.verify(wrong_code_claim, [hit])
    assert res_bad["result"] == "not_found"


def test_verifier_circular_5260_gated_contradicts_falls_back_to_support(monkeypatch):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda prompt, system_prompt=None: {
            "result": "supports",
            "hit_index": 0,
            "clause": "ungrounded clause",
        },
    )
    hit = {
        "file": "5260-Revision-Subject-Code-_E2_80_93MAS-I-Sem-MTech-5.pdf",
        "page": 1,
        "circular_no": "VTU/BGM/CIR/010/2026/52G",
        "date": "2026-12-10",
        "text": (
            "VISVESVARAYA TECHNOLOGICAL UNIVERSITY, BELAGAVI\n"
            "REF:VTU/BGM/CIR/010/2026/52G\n"
            "DATE:\n1 0 DEC 2026\n"
            "Sub: Revision of Subject Code for Mathematical Concepts for Aerospace Engineering (MAS) "
            "in the First Semester M.Tech programme.\n"
            "Old Subject Code: 1MMAT101\n"
            "Revised Subject Code: 1MMAS101\n"
        ),
    }
    valid_claim = {
        "event": "revision",
        "exam": "First Semester M.Tech",
        "circular_no": "5260",
        "notice_date": "2026-12-10",
        "issuer": "VTU",
        "is_negated": False,
        "raw_text": (
            "VTU has issued a notification dated 10-12-2026 regarding the revision of the subject code "
            "for Mathematical Concepts for Aerospace Engineering (MAS) to 1MMAS101 as per Circular No. 5260."
        ),
    }
    res = verifier.verify(valid_claim, [hit])
    assert res["result"] == "supports"
    assert res["file"] == "5260-Revision-Subject-Code-_E2_80_93MAS-I-Sem-MTech-5.pdf"
    assert res["page"] == 1


def test_verifier_circular_870_rejects_unrelated_complying_pdf(monkeypatch):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "not_found"},
    )
    complying_hit = {
        "file": "complying.pdf",
        "page": 1,
        "circular_no": "VTU/BGM/870",
        "date": "2018-05-03",
        "text": "Visvesvaraya Technological University\nDate : 3 MAY 2018\nSub: Complying with AICTE norms.",
    }
    claim_870 = {
        "event": None,
        "exam": "3rd semester",
        "circular_no": "870",
        "notice_date": "2026-12-15",
        "issuer": "VTU",
        "is_negated": False,
        "raw_text": "VTU Circular No. 870 dated 15.12.2026 regarding 3rd semester timetable.",
    }
    res = verifier.verify(claim_870, [complying_hit])
    assert res["result"] == "not_found"


def test_verifier_circular_870_page4_contradicts_and_page1_comments_ignored(monkeypatch):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "not_found"},
    )
    page1_hit = {
        "file": "2026-08_timetable_02.pdf",
        "page": 1,
        "circular_no": "VTU/BGM/Exam/870",
        "date": "2026-08-25",
        "text": (
            "VTU Circular No. 870\n"
            "Suggestions / comments are welcome, but must be submitted on or before 25-08-2026."
        ),
    }
    page4_hit = {
        "file": "2026-08_timetable_02.pdf",
        "page": 4,
        "circular_no": "VTU/BGM/Exam/870",
        "date": "2026-08-25",
        "text": (
            "B.E. (2022 Scheme) III-Semester Revised Draft Time Table\n"
            "Date of Examination: 16-09-2026 to 12-10-2026\n"
        ),
    }
    claim_870 = {
        "event": "postponement",
        "exam": "3rd semester",
        "new_date": "2026-12-15",
        "circular_no": "870",
        "issuer": "VTU",
        "is_negated": False,
        "raw_text": "VTU Circular No. 870 dated 15.12.2026 regarding 3rd semester timetable.",
    }
    # Page 1 comments deadline alone must not contradict
    res_p1 = verifier.verify(claim_870, [page1_hit])
    assert res_p1["result"] == "not_found"

    # Missing evidence -> not_found
    res_empty = verifier.verify(claim_870, [])
    assert res_empty["result"] == "not_found"

    # Page 4 timetable -> grounded contradiction or not_found (never complying.pdf)
    res_p4 = verifier.verify(claim_870, [page4_hit])
    assert res_p4["result"] in {"contradicts", "not_found"}


def test_verifier_circular_870_includes_rank3_page4_hit(monkeypatch):
    captured = {}

    def _fake_chat(prompt, system_prompt=None):
        import json as _json
        captured["payload"] = _json.loads(prompt)
        return {"result": "not_found"}

    monkeypatch.setattr(verifier, "chat_json", _fake_chat)
    hits = [
        {
            "file": "2026-08_timetable_04.pdf",
            "page": 1,
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/896",
            "text": "VTU/Exam/QPDS/CW(1)/2026-2027/896 Draft Time Table",
        },
        {
            "file": "2026-08_timetable_02.pdf",
            "page": 1,
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "text": "VTU/Exam/QPDS/CW(1)/2026-2027/870 Date: 2 2 AUG 2026",
        },
        {
            "file": "2026-08_timetable_02.pdf",
            "page": 4,
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "text": "B.E. (2022 Scheme) III-Semester Revised Draft Time Table 16-09-2026 to 12-10-2026",
        },
    ]
    claim = {
        "event": "postponement",
        "exam": "3rd semester",
        "new_date": "2026-12-15",
        "circular_no": "870",
        "issuer": "VTU",
        "is_negated": False,
        "raw_text": "VTU Circular No. 870 dated 15.12.2026 regarding 3rd semester timetable.",
    }
    selected = verifier._select_verify_hits(claim, hits, 5)
    assert ("2026-08_timetable_02.pdf", 4) in [(h.get("file"), h.get("page")) for h in selected]



def test_verifier_circular_870_page4_chunk_without_timetable_word():
    page4_chunk = {
        "file": "2026-08_timetable_02.pdf",
        "page": 4,
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "text": (
            "B.E. (2022 Scheme) III - Semester\n"
            "16-09-2026, Wednesday\n"
            "12-10-2026, Monday\n"
        ),
    }
    for bad_date in ("2026-12-15", "2026-09-05"):
        claim = {
            "event": "timetable",
            "exam": "3rd semester",
            "new_date": bad_date,
            "circular_no": "870",
            "issuer": "VTU",
            "notice_date": None,
            "is_negated": False,
            "raw_text": f"VTU Circular No. 870: 3rd semester exam on {bad_date}.",
        }
        res = verifier._hit_contradicts_claim(claim, page4_chunk)
        assert res is not None
        assert res["result"] == "contradicts"
        assert res["file"] == "2026-08_timetable_02.pdf"
        assert res["page"] == 4
        assert "16-09-2026 to 12-10-2026" in (res.get("clause") or "")

    # Inside schedule -> no contradiction
    in_claim = {
        "event": "timetable",
        "exam": "3rd semester",
        "new_date": "2026-09-25",
        "circular_no": "870",
        "issuer": "VTU",
        "notice_date": None,
        "is_negated": False,
        "raw_text": "VTU Circular No. 870: 3rd semester exam on 25.09.2026.",
    }
    assert verifier._hit_contradicts_claim(in_claim, page4_chunk) is None


def test_verifier_circular_870_page1_publication_date_integration(monkeypatch):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: pytest.fail("Deterministic publication-date contradiction should not call LLM"),
    )
    hits = [
        {
            "file": "2026-08_timetable_04.pdf",
            "page": 1,
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/896",
            "date": "2026-08-25",
            "text": "VTU/Exam/QPDS/CW(1)/2026-2027/896 Draft Time Table",
        },
        {
            "file": "2026-08_timetable_02.pdf",
            "page": 1,
            "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
            "date": "2026-08-22",
            "text": (
                "VTU/Exam/QPDS/CW(1)/2026-2027/870\n"
                "Date: 2 2 AUG 2026\n"
                "CIRCULAR\n"
                "Sub: Revised Draft Time Table for B.E./B.Tech. III-Semester."
            ),
        },
    ]
    for bad_date in ("2026-12-15", "2026-09-05"):
        claim = {
            "event": "timetable",
            "exam": "3rd semester",
            "new_date": None,
            "circular_no": "870",
            "issuer": "VTU",
            "notice_date": bad_date,
            "is_negated": False,
            "raw_text": f"VTU Circular No. 870 dated {bad_date} regarding 3rd semester timetable.",
        }
        res = verifier.verify(claim, hits)
        assert res["result"] == "contradicts"
        assert res["file"] == "2026-08_timetable_02.pdf"
        assert res["page"] == 1
        assert "2 2 AUG 2026" in (res.get("clause") or "")


def test_verifier_circular_870_cross_page_metadata_date_support(monkeypatch):
    monkeypatch.setattr(
        verifier,
        "chat_json",
        lambda *a, **kw: {"result": "not_found"},
    )
    page4_hit = {
        "file": "2026-08_timetable_02.pdf",
        "page": 4,
        "circular_no": "VTU/Exam/QPDS/CW(1)/2026-2027/870",
        "date": "2026-08-22",
        "text": (
            "Revised Draft Time Table for Eligible Students of B.E./B.Tech.\n"
            "B.E. (2022 Scheme) III - Semester\n"
            "16-09-2026, Wednesday\n"
            "12-10-2026, Monday\n"
        ),
    }
    valid_claim = {
        "event": "timetable",
        "exam": "III Semester 2022 Scheme",
        "new_date": None,
        "circular_no": "870",
        "issuer": "VTU",
        "notice_date": "2026-08-22",
        "is_negated": False,
        "raw_text": (
            "VTU issued Circular No. 870 dated 22.08.2026 regarding the revised draft timetable "
            "for B.E. (2022 Scheme) III Semester examinations."
        ),
    }
    res = verifier.verify(valid_claim, [page4_hit])
    assert res["result"] == "supports"
    assert res["file"] == "2026-08_timetable_02.pdf"
    assert res["page"] == 4
