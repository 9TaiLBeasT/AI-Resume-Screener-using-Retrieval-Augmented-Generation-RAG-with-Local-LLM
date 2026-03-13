import streamlit as st
import os
import requests
import base64
import pandas as pd
import rag_chain
from resume_loader import load_resumes, SUPPORTED_IMAGE_EXTS
from text_splitter import split_documents
from vector_store import create_vector_store

st.set_page_config(page_title="AI Resume Screener", page_icon="📄", layout="wide")

st.title("📄 AI Resume Screener")
st.markdown("Upload resumes and chat with your AI assistant to find the best talent.")

# ─── Ollama Health Check ──────────────────────────────────────────────────────
def check_ollama():
    try:
        r = requests.get("http://localhost:11434", timeout=3)
        return r.status_code == 200
    except Exception:
        return False

if not check_ollama():
    st.error(
        "⚠️ **Ollama is not running!** The AI model cannot be reached.\n\n"
        "Please start it by running `ollama serve` in a terminal and refresh."
    )
    st.stop()

# ─── Session State Initialization ─────────────────────────────────────────────
if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "view_pdf" not in st.session_state:
    st.session_state.view_pdf = None

# Helper: Display PDF
def display_pdf(file_path):
    with open(file_path, "rb") as f:
        base64_pdf = base64.b64encode(f.read()).decode('utf-8')
    pdf_display = f'<iframe src="data:application/pdf;base64,{base64_pdf}" width="100%" height="800" type="application/pdf"></iframe>'
    st.markdown(pdf_display, unsafe_allow_html=True)

# ─── Sidebar: Document Processing & Management ───────────────────────────────
with st.sidebar:
    st.header("📂 Document Processing")
    
    extraction_mode = st.radio(
        "Extraction Mode",
        options=["text", "ocr"],
        format_func=lambda x: "📝 Text Extraction" if x == "text" else "🔍 OCR Extraction",
        help="Text mode is faster for digital PDFs. OCR is for scanned files."
    )

    accepted_types = ["pdf"] + [ext.lstrip(".") for ext in SUPPORTED_IMAGE_EXTS]
    uploaded_files = st.file_uploader("Upload Resumes", type=accepted_types, accept_multiple_files=True)

    if st.button("⚙️ Process & Index Resumes"):
        if not uploaded_files:
            st.warning("Please upload files first.")
        else:
            with st.spinner("Processing..."):
                os.makedirs("resumes", exist_ok=True)
                for f in uploaded_files:
                    with open(os.path.join("resumes", f.name), "wb") as out:
                        out.write(f.getbuffer())
                docs = load_resumes("resumes", mode=extraction_mode)
                if docs:
                    chunks = split_documents(docs)
                    create_vector_store(chunks)
                    st.session_state.rag_chain = rag_chain.create_rag_chain()
                    st.success("✅ Ready!")
                    st.rerun()

    st.markdown("---")
    st.markdown("**🗂️ Resume Manager**")
    resume_files = sorted(os.listdir("resumes")) if os.path.exists("resumes") else []
    for fname in resume_files:
        col1, col2 = st.columns([4, 1])
        if col1.button(f"👁️ {fname}", key=f"view_{fname}", use_container_width=True):
            st.session_state.view_pdf = os.path.join("resumes", fname)
        if col2.button("🗑️", key=f"del_{fname}"):
            os.remove(os.path.join("resumes", fname))
            st.session_state.rag_chain = None
            st.rerun()

    if st.button("🧹 Clear All"):
        import shutil
        for folder in ["resumes", "vector_index"]:
            if os.path.exists(folder):
                shutil.rmtree(folder)
                os.makedirs(folder)
        st.session_state.messages = []
        st.session_state.rag_chain = None
        st.rerun()

# ─── Main Interface: Chat & PDF Viewer ────────────────────────────────────────
chat_col, pdf_col = st.columns([1, 1] if st.session_state.view_pdf else [1, 0.001])

with chat_col:
    # Display Chat History
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat Input
    if query := st.chat_input("Ask about your candidates..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        # Generate Assistant Response
        with st.chat_message("assistant"):
            with st.status("🔄 Thinking...", expanded=False) as status:
                if st.session_state.rag_chain is None:
                    st.session_state.rag_chain = rag_chain.create_rag_chain()
                
                # Build chat history string for context
                history_str = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in st.session_state.messages[:-1]])
                
                def on_retrieved(n):
                    status.write(f"📄 Found **{n}** relevant resume(s). Analyzing...")

                answer, source_docs = rag_chain.ask_question(
                    query, 
                    st.session_state.rag_chain, 
                    chat_history=history_str,
                    progress_callback=on_retrieved
                )
                status.update(label=f"✅ Analysis complete", state="complete")
            
            st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer, "sources": source_docs})

    # Show PDF view buttons for the last message
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
        last_msg = st.session_state.messages[-1]
        if "sources" in last_msg and last_msg["sources"]:
            st.caption("🔍 View Source Resumes:")
            unique_sources = sorted(list(set(d.metadata.get("source") for d in last_msg["sources"] if d.metadata.get("source"))))
            cols = st.columns(len(unique_sources))
            for i, src in enumerate(unique_sources):
                if cols[i].button(f"👁️ {src}", key=f"btn_{src}_{len(st.session_state.messages)}"):
                    st.session_state.view_pdf = os.path.join("resumes", src)
                    st.rerun()

            with st.expander("🔎 View Retrieved Text Chunks"):
                for doc in last_msg["sources"]:
                    st.markdown(f"**📄 {doc.metadata.get('source')}** (Page {doc.metadata.get('page')})")
                    st.text(doc.page_content[:500] + "...")
                    st.markdown("---")

    # Export & Controls
    if st.session_state.messages:
        st.markdown("---")
        col1, col2 = st.columns(2)
        if col1.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        
        if col2.button("📥 Export Analysis to CSV", use_container_width=True):
            import re
            assistant_msgs = [m for m in st.session_state.messages if m["role"] == "assistant"]
            if assistant_msgs:
                last_text = assistant_msgs[-1]["content"]
                lines = [l for l in last_text.split("\n") if "|" in l and "---" not in l]
                if len(lines) > 1:
                    headers = [h.strip() for h in lines[0].split("|") if h.strip()]
                    data = []
                    for row_line in lines[1:]:
                        row = [r.strip() for r in row_line.split("|") if r.strip()]
                        if len(row) >= len(headers):
                            data.append(row[:len(headers)])
                    df = pd.DataFrame(data, columns=headers)
                    csv = df.to_csv(index=False).encode('utf-8')
                    st.download_button("📥 Click to Download hr_analysis.csv", csv, "hr_analysis.csv", "text/csv")
                else:
                    st.warning("No tabular data found in the last response to export.")
            else:
                st.info("No analysis found to export.")

with pdf_col:
    if st.session_state.view_pdf:
        st.subheader(f"📄 Viewing: {os.path.basename(st.session_state.view_pdf)}")
        if st.button("❌ Close Viewer"):
            st.session_state.view_pdf = None
            st.rerun()
        display_pdf(st.session_state.view_pdf)
