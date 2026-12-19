"""
VeriSync Streamlit Application.
Web interface to verify forwarded VTU notices.
"""
import hashlib
import os
import threading
import streamlit as st

_HF_CACHE_DIR = os.path.expanduser(
    "~/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2"
)
if os.path.isdir(_HF_CACHE_DIR):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

from core import llm
from core.pipeline import verify_notice
from core.screenshot_ocr import extract_text_from_screenshot

st.set_page_config(
    page_title="VeriSync - VTU Notice Verifier",
    page_icon="🔍",
    layout="centered",
)


@st.cache_resource(show_spinner=False)
def _init_llm_warmup() -> dict:
    """Start non-blocking background warmup of index, embeddings, and Ollama once."""
    lock = threading.Lock()
    state = {"ready": False, "error": None, "lock": lock}

    def _worker() -> None:
        with lock:
            try:
                from core.index import get_index, get_embeddings
                get_index()
                get_embeddings()
            except Exception as exc:
                state["error"] = str(exc)
            try:
                llm.warmup_model()
            except Exception as exc:
                state["error"] = state["error"] or str(exc)
            finally:
                state["ready"] = True

    threading.Thread(target=_worker, daemon=True).start()
    return state


_warmup_state = _init_llm_warmup()
warmup_placeholder = st.empty()
if not _warmup_state.get("ready"):
    warmup_placeholder.caption("Background model warmup in progress...")
elif _warmup_state.get("error"):
    warmup_placeholder.caption("Background warmup completed with fallback (models load on demand).")
else:
    warmup_placeholder.empty()

st.title("VeriSync: Is this VTU notice real?")
st.write(
    "Paste forwarded VTU circular text or WhatsApp message below, or upload a screenshot to extract text for review."
)

with st.sidebar:
    st.header("How It Works")
    st.markdown(
        "1. **Extract Claim**: Identify the exam, dates, and circular number from the notice.\n"
        "2. **Search Circulars**: Retrieve relevant excerpts from collected VTU circulars.\n"
        "3. **Verify & Check**: Compare the claim against retrieved excerpts and run rule checks."
    )
    st.header("Verdict Meanings")
    st.markdown(
        "- **Verified**: An official circular supports the claim and no hard warnings were found.\n"
        "- **Contradicted**: An official circular contradicts the claim.\n"
        "- **Unverified**: No matching official circular was found, or a hard warning or error occurred."
    )
    st.caption("Prototype. Checks against collected VTU circulars only.")

# Manage input in session_state for example buttons, Clear button, and screenshot OCR
if "notice_text" not in st.session_state:
    st.session_state["notice_text"] = (
        "VTU Notification: 3rd sem examinations scheduled from 5th Dec are postponed to 12th Dec 2026."
    )
if "last_screenshot_sig" not in st.session_state:
    st.session_state["last_screenshot_sig"] = None
if "ocr_error" not in st.session_state:
    st.session_state["ocr_error"] = None
if "ocr_warnings" not in st.session_state:
    st.session_state["ocr_warnings"] = []

# Screenshot upload (PNG, JPG, JPEG) -> OCR fills notice_text for manual review
uploaded_file = st.file_uploader(
    "Upload a notice screenshot (optional):",
    type=["png", "jpg", "jpeg"],
    help="Supported formats: PNG, JPG, JPEG. Extracted text will be placed in the box below for you to review and edit before verifying.",
)

if uploaded_file is None:
    st.session_state["last_screenshot_sig"] = None
    st.session_state["ocr_error"] = None
    st.session_state["ocr_warnings"] = []
else:
    image_bytes = uploaded_file.getvalue()
    sig = f"{uploaded_file.name}:{len(image_bytes)}:{hashlib.sha256(image_bytes).hexdigest()}"
    if sig != st.session_state["last_screenshot_sig"]:
        with st.spinner("Extracting text from screenshot..."):
            ocr_result = extract_text_from_screenshot(image_bytes, filename=uploaded_file.name)
        st.session_state["last_screenshot_sig"] = sig
        if ocr_result["ok"]:
            st.session_state["notice_text"] = ocr_result["text"]
            st.session_state["ocr_error"] = None
            st.session_state["ocr_warnings"] = ocr_result.get("warnings", [])
        else:
            st.session_state["ocr_error"] = ocr_result.get("error") or "Failed to read screenshot."
            st.session_state["ocr_warnings"] = []

if st.session_state["ocr_error"]:
    st.error(f"⚠️ Screenshot OCR Error: {st.session_state['ocr_error']} You can still type or paste the notice text below.")

for warn in st.session_state["ocr_warnings"]:
    st.warning(f"⚠️ {warn}")


def _clear_notice() -> None:
    st.session_state["notice_text"] = ""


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

# Text area input (bound to session_state["notice_text"] so edits persist)
message = st.text_area(
    "Forwarded Notice Text:",
    key="notice_text",
    height=150,
    help="Paste the full text of the forwarded notice or circular excerpt, or review/edit text extracted from a screenshot.",
)

col_verify, col_clear = st.columns([3, 1])
with col_verify:
    verify_clicked = st.button("Verify Notice", type="primary")
with col_clear:
    st.button("Clear", on_click=_clear_notice)

if verify_clicked:
    if not message.strip():
        st.warning("Please paste or type a notice text first.")
    elif len(message) > 3000:
        st.warning("Notice text is over 3000 characters. Please shorten it before verifying.")
    else:
        try:
            with st.spinner("Analyzing notice and checking evidence..."):
                if not _warmup_state.get("ready"):
                    with _warmup_state["lock"]:
                        pass
                    warmup_placeholder.empty()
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
        verdict_norm = str(verdict).strip().lower()

        # Green/red/yellow status box
        if verdict_norm == "verified":
            st.success("### Verdict: VERIFIED\nOfficial circular supports this notice.")
        elif verdict_norm == "contradicted":
            st.error("### Verdict: CONTRADICTED\nOfficial circular contradicts the claim in this notice.")
        else:
            st.warning("### Verdict: UNVERIFIED\nNo official circular found to confirm this claim, or suspicious elements detected.")

        # Plain-English sentence built only from verdict and evidence.circular_no
        evidence = result.get("evidence") or {}
        cited_circular = evidence.get("circular_no")
        if verdict == "Verified":
            if cited_circular:
                st.write(f"The claim matches the cited circular ({cited_circular}).")
            else:
                st.write("The claim matches the cited circular.")
        elif verdict == "Contradicted":
            if cited_circular:
                st.write(f"The claim does not match the cited circular ({cited_circular}).")
            else:
                st.write("The claim does not match the cited circular.")
        else:
            st.write("No matching official circular was found, and this does not mean the notice is fake.")

        # Caption required by guidelines
        st.caption("Unverified does not mean fake.")

        # Forgery Flags
        flags = result.get("flags", [])
        if flags:
            st.subheader("Warnings")
            for flag in flags:
                severity = flag.get("severity", "soft").upper()
                rule = flag.get("rule", "Unknown")
                detail = flag.get("detail", "")
                st.caption(f"**[{severity}] {rule}**: {detail}")
            st.caption("Soft warnings are only hints; hard warnings mean something is clearly wrong.")

        # Extracted Claim JSON
        st.subheader("📋 Extracted Claim")
        st.json(result.get("claim", {}))

        # Evidence Details
        st.subheader("📑 Evidence")
        evidence = result.get("evidence") or {}
        col1, col2, col3 = st.columns(3)
        col1.metric("Circular No", evidence.get("circular_no") or "None")
        col2.metric("Source File", evidence.get("file") or "None")
        col3.metric("Page", str(evidence.get("page") if evidence.get("page") is not None else "None"))

        prov = result.get("official_provenance") or {}
        if prov.get("used_official_fallback") and (prov.get("official_pdf_url") or prov.get("official_source_url")):
            st.caption("Official VTU Source Provenance")
            if prov.get("official_source_url"):
                st.markdown(f"- **Official Post:** {prov['official_source_url']}")
            if prov.get("official_pdf_url"):
                st.markdown(f"- **Official PDF:** {prov['official_pdf_url']} (Page {prov.get('official_page') or 'N/A'})")

        clause = evidence.get("clause")
        if clause:
            st.markdown(f"**Official Clause Cited:**\n> {clause}")
        else:
            st.write("No matching official clause cited.")

        hits = result.get("hits", [])
        if verdict_norm == "unverified":
            claim_obj = result.get("claim", {})
            if not hits:
                st.info("Reason: No matching documents were retrieved from the indexed circulars.")
            elif not any(claim_obj.get(k) for k in ("circular_no", "new_date", "notice_date", "exam")):
                st.info("Reason: The notice lacks specific verifiable details (circular number, date, or exam).")
            else:
                st.info(
                    "Reason: Retrieved documents did not match the claimed event, date, programme, "
                    "or university (issuer) requirements."
                )
            if hits:
                st.markdown("**Closest Retrieved Documents (Not Proof):**")
                for idx, hit in enumerate(hits[:3], 1):
                    st.caption(
                        f"{idx}. `{hit.get('file', 'N/A')}` (Page {hit.get('page', 'N/A')}) "
                        f"— Circular: `{hit.get('circular_no') or 'None'}`"
                    )

        # Expander showing retrieved hits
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
