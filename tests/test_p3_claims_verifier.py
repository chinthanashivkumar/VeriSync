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
            "clause": "Rank 0 circular text",
        }

    monkeypatch.setattr(verifier, "chat_json", fake_chat_json)

    five_hits = [
        {
            "text": f"Rank {i} circular text",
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
            "clause": "Official clause for 1 hit",
        }

    monkeypatch.setattr(verifier, "chat_json", fake_one_hit_chat)
    one_hit = [
        {
            "text": "Official clause for 1 hit",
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
