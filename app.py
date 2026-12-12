"""
VeriSync Streamlit Application.
Web interface to verify forwarded VTU notices.
"""
import os
import streamlit as st

_HF_CACHE_DIR = os.path.expanduser(
    "~/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2"
)
if os.path.isdir(_HF_CACHE_DIR):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

from core import llm
from core.pipeline import verify_notice

st.set_page_config(
    page_title="VeriSync - VTU Notice Verifier",
    page_icon="🔍",
    layout="centered",
)


@st.cache_resource(show_spinner=False)
def _init_llm_warmup() -> bool:
    """Warm up the Ollama model and preload the retrieval index once per server process."""
    try:
        from core.index import get_index
        get_index()
    except Exception:
        pass
    try:
        llm.warmup_model()
        return True
    except Exception:
        return False


_init_llm_warmup()

st.title("VeriSync: Is this VTU notice real?")
st.write(
    "Paste forwarded VTU circular text or WhatsApp message below to verify its authenticity against official circulars."
)

# Manage input in session_state for example buttons
if "notice_text" not in st.session_state:
    st.session_state["notice_text"] = (
        "VTU Notification: 3rd sem examinations scheduled from 5th Dec are postponed to 12th Dec 2026."
    )

# Three example buttons
st.write("Or try an example notice:")
col_ex1, col_ex2, col_ex3 = st.columns(3)
with col_ex1:
    if st.button("Example: Real Notice"):
        st.session_state["notice_text"] = (
            "VTU Circular Ref. No. VTU/BGM/Reg(E)/PS/Circular/2026-2027/781 dated 10.08.2026 "
            "regarding application for various documents issued from Examination Section."
        )
with col_ex2:
    if st.button("Example: Changed Date"):
        st.session_state["notice_text"] = (
            "VTU Notification: Exams under VTU/Exam/QPDS/CW(1)/2026-2027/870 originally scheduled "
            "for 22.08.2026 are postponed to 15.12.2026."
        )
with col_ex3:
    if st.button("Example: Made-up Notice"):
        st.session_state["notice_text"] = (
            "URGENT VTU NOTICE: All engineering semester examinations are cancelled and all students "
            "are auto-promoted! Circular ABC-123 dated 01.01.1980."
        )

# Text area input
message = st.text_area(
    "Forwarded Notice Text:",
    value=st.session_state["notice_text"],
    height=150,
    help="Paste the full text of the forwarded notice or circular excerpt.",
)

if st.button("Verify Notice", type="primary"):
    if not message.strip():
        st.warning("Please paste or type a notice text first.")
    else:
        try:
            with st.spinner("Analyzing notice and checking evidence..."):
                result = verify_notice(message)
        except Exception as exc:
            result = {
                "verdict": "Unverified",
                "claim": {},
                "evidence": {},
                "flags": [],
                "hits": [],
                "error": f"Verification failed: {exc}",
            }

        # Visible error message if pipeline recorded an error
        if "error" in result:
            st.error(f"⚠️ Pipeline Error: {result['error'] or 'Unknown error'}")

        verdict = result.get("verdict", "Unverified")

        # Green/red/yellow status box
        if verdict == "Verified":
            st.success("### Verdict: VERIFIED\nOfficial circular supports this notice.")
        elif verdict == "Contradicted":
            st.error("### Verdict: CONTRADICTED\nOfficial circular contradicts the claim in this notice.")
        else:
            st.warning("### Verdict: UNVERIFIED\nNo official circular found to confirm this claim, or suspicious elements detected.")

        # Caption required by guidelines
        st.caption("Unverified does not mean fake.")

        # Forgery Flags
        flags = result.get("flags", [])
        if flags:
            st.subheader("🚩 Detected Flags")
            for flag in flags:
                severity = flag.get("severity", "soft").upper()
                rule = flag.get("rule", "Unknown")
                detail = flag.get("detail", "")
                st.caption(f"**[{severity}] {rule}**: {detail}")

        # Extracted Claim JSON
        st.subheader("📋 Extracted Claim")
        st.json(result.get("claim", {}))

        # Evidence Details
        st.subheader("📑 Evidence")
        evidence = result.get("evidence", {})
        col1, col2, col3 = st.columns(3)
        col1.metric("Circular No", evidence.get("circular_no") or "None")
        col2.metric("Source File", evidence.get("file") or "None")
        col3.metric("Page", str(evidence.get("page") if evidence.get("page") is not None else "None"))

        clause = evidence.get("clause")
        if clause:
            st.markdown(f"**Official Clause Cited:**\n> {clause}")
        else:
            st.write("No matching official clause cited.")

        # Expander showing retrieved hits
        hits = result.get("hits", [])
        with st.expander(f"🔍 Retrieved Evidence Hits ({len(hits)})"):
            if hits:
                for idx, hit in enumerate(hits, 1):
                    score = hit.get("score")
                    score_str = f"{score:.3f}" if isinstance(score, (int, float)) else str(score or "N/A")
                    st.markdown(
                        f"**Hit {idx}** (Score: `{score_str}`) | File: `{hit.get('file', 'N/A')}` | Page: `{hit.get('page', 'N/A')}`"
                    )
                    st.text(hit.get("text", "")[:300] + ("..." if len(hit.get("text", "")) > 300 else ""))
            else:
                st.write("No retrieved hits found.")
