"""Reusable P3-owned 14-scenario live 113-PDF E2E test suite.

Run with:
    RUN_LIVE_E2E=1 HF_HUB_OFFLINE=1 OLLAMA_MODEL=qwen2.5:3b-instruct venv\\Scripts\\pytest.exe tests\\test_p3_e2e_corpus.py -v -s
"""

from __future__ import annotations

import os
import time
import pytest

import core.pipeline as pipeline


SCENARIOS = [
    (
        "870_genuine",
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22-08-2026 regarding Revised Draft Time Table for B.E./B.Tech. Summer/Makeup Examination June/July 2026.",
        "Verified",
    ),
    (
        "870_wrong_date",
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 25-08-2026 regarding DraftTime Table of B.E./B.Tech. III-Semester examination.",
        "Contradicted",
    ),
    (
        "870_postpone_15_12",
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 originally scheduled for 22.08.2026 are postponed to 15.12.2026.",
        "Contradicted",
    ),
    (
        "870_auto_promo",
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/870 announcing automatic promotion of all B.E./B.Tech. students without examination.",
        "Unverified",
    ),
    (
        "781_genuine_short",
        "VTU circular VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 regarding obtaining documents through EDDTS.",
        "Verified",
    ),
    (
        "781_genuine_full",
        "VTU circular VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 regarding obtaining documents through Electronic Document Delivery and Tracking System (EDDTS).",
        "Verified",
    ),
    (
        "781_refund",
        "VTU circular VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 regarding tuition fee refund for hostel students.",
        "Unverified",
    ),
    (
        "b702_genuine",
        "VTU notice: B.E./B.Tech. VII Semester B**702 exam scheduled on 17-06-2026 is rescheduled to 30-05-2026.",
        "Verified",
    ),
    (
        "77_genuine",
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/77 dated 22-04-2026 regarding Revised Time Table for Unmapped Subject of B.Arch. Examination.",
        "Verified",
    ),
    (
        "77_wrong_date",
        "VTU circular VTU/Exam/QPDS/CW(1)/2026-2027/77 dated 25-04-2026 regarding Revised Time Table for Unmapped Subject of B.Arch. Examination.",
        "Contradicted",
    ),
    (
        "4837_genuine",
        "VTU circular VTU/BGM/Aca/SA/Cirs/2023-24/4837 dated 12-12-2023 regarding UGC Redressal of Grievances of Students Regulations, 2023.",
        "Verified",
    ),
    (
        "anna_fake",
        "Anna University circular VTU/Exam/QPDS/CW(1)/2026-2027/870 dated 22-08-2026 regarding tuition fee refund.",
        "Unverified",
    ),
    (
        "fake_99999",
        "VTU circular VTU/BGM/Reg(E)/2026-2027/99999 regarding cancellation of all semester examinations.",
        "Unverified",
    ),
    (
        "unstruct_freeform",
        "I heard VTU cancelled all 3rd semester exams next week because of heavy rain.",
        "Unverified",
    ),
]


@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_E2E") != "1",
    reason="Set RUN_LIVE_E2E=1 to run live 113-PDF + Ollama E2E scenarios.",
)
@pytest.mark.parametrize("name,notice,expected_verdict", SCENARIOS, ids=[s[0] for s in SCENARIOS])
def test_p3_live_e2e_scenario(name: str, notice: str, expected_verdict: str):
    start = time.perf_counter()
    res = pipeline.verify_notice(notice)
    elapsed = time.perf_counter() - start
    print(f"\n[E2E] {name}: verdict={res.get('verdict')} expected={expected_verdict} time={elapsed:.2f}s")
    assert res.get("verdict") == expected_verdict
