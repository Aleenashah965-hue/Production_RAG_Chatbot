import os
import uuid
import datetime as dt

import requests
import streamlit as st
from dotenv import load_dotenv


# ===========================================================
# Configuration
# ===========================================================

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
API_KEY = os.getenv("API_KEY", "")

HEALTH_ENDPOINT = f"{API_BASE_URL}/health"
UPLOAD_ENDPOINT = f"{API_BASE_URL}/documents/upload"
DOCUMENTS_ENDPOINT = f"{API_BASE_URL}/documents"
CHAT_ENDPOINT = f"{API_BASE_URL}/chat"

MAX_FILE_SIZE_MB = 25
ALLOWED_EXTENSIONS = ["pdf", "txt", "docx", "md"]


# ===========================================================
# Page setup
# ===========================================================

st.set_page_config(
    page_title="Production RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .app-header {
        padding: 1.25rem 1.5rem;
        border-radius: 14px;
        background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%);
        color: white;
        margin-bottom: 1.5rem;
    }
    .app-header h1 {
        margin: 0;
        font-size: 1.6rem;
    }
    .app-header p {
        margin: 0.25rem 0 0 0;
        opacity: 0.9;
        font-size: 0.95rem;
    }
    .stat-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128,128,128,0.25);
        border-radius: 12px;
        padding: 0.9rem 1rem;
        text-align: center;
    }
    .source-chip {
        display: inline-block;
        padding: 0.15rem 0.6rem;
        margin: 0.15rem 0.25rem 0.15rem 0;
        border-radius: 999px;
        background: rgba(79, 70, 229, 0.12);
        color: #4F46E5;
        font-size: 0.8rem;
        font-weight: 600;
        border: 1px solid rgba(79, 70, 229, 0.25);
    }
    .doc-row {
        padding: 0.4rem 0.6rem;
        border-radius: 8px;
        border: 1px solid rgba(128,128,128,0.2);
        margin-bottom: 0.4rem;
        font-size: 0.85rem;
    }
    .status-dot {
        display: inline-block;
        width: 9px;
        height: 9px;
        border-radius: 50%;
        margin-right: 6px;
    }
    footer {visibility: hidden;}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.markdown(
    """
    <div class="app-header">
        <h1>🤖 Production RAG Chatbot</h1>
        <p>Streamlit frontend for your FastAPI + Gemini + ChromaDB RAG backend.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ===========================================================
# Session state defaults
# ===========================================================

DEFAULTS = {
    "messages": [],
    "session_id": str(uuid.uuid4()),
    "last_error": None,
    "documents": [],          # cached list from GET /documents
    "documents_loaded": False,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ===========================================================
# Backend API helpers
# ===========================================================

def api_headers(json_content: bool = False):
    headers = {}
    if API_KEY:
        headers["X-API-Key"] = API_KEY
    if json_content:
        headers["Content-Type"] = "application/json"
    return headers


def check_health():
    try:
        response = requests.get(HEALTH_ENDPOINT, headers=api_headers(), timeout=10)
        if response.status_code == 200:
            return True, response.json()
        return False, {"error": f"HTTP {response.status_code}"}
    except requests.exceptions.RequestException as e:
        return False, {"error": str(e)}


def list_documents():
    try:
        response = requests.get(DOCUMENTS_ENDPOINT, headers=api_headers(), timeout=30)
        if response.status_code == 200:
            data = response.json()
            # Support either {"documents": [...]} or a bare list
            if isinstance(data, dict):
                return data.get("documents", data.get("items", []))
            return data
        st.session_state.last_error = f"GET /documents failed: HTTP {response.status_code}"
        return []
    except requests.exceptions.RequestException as e:
        st.session_state.last_error = str(e)
        return []


def upload_file(uploaded_file):
    try:
        files = {
            "file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                uploaded_file.type or "application/octet-stream",
            )
        }
        response = requests.post(
            UPLOAD_ENDPOINT,
            files=files,
            headers=api_headers(),
            timeout=120,
        )
        return response
    except requests.exceptions.RequestException as e:
        st.session_state.last_error = str(e)
        return None


def delete_document(source_name: str):
    try:
        response = requests.delete(
            f"{DOCUMENTS_ENDPOINT}/{source_name}",
            headers=api_headers(),
            timeout=30,
        )
        return response
    except requests.exceptions.RequestException as e:
        st.session_state.last_error = str(e)
        return None


def ask_question(question: str, session_id: str = ""):
    try:
        payload = {"question": question, "session_id": session_id}
        response = requests.post(
            CHAT_ENDPOINT,
            headers=api_headers(json_content=True),
            json=payload,
            timeout=120,
        )
        return response
    except requests.exceptions.RequestException as e:
        st.session_state.last_error = str(e)
        return None


# ===========================================================
# Sidebar
# ===========================================================

with st.sidebar:
    # ---- Backend health ----
    st.subheader("🔌 Backend")
    healthy, health_data = check_health()

    if healthy:
        st.markdown(
            '<span class="status-dot" style="background:#22c55e;"></span>**Connected**',
            unsafe_allow_html=True,
        )
        vs_connected = health_data.get("vector_store_connected") if isinstance(health_data, dict) else None
        if vs_connected is not None:
            st.caption(f"Vector store connected: {vs_connected}")
    else:
        st.markdown(
            '<span class="status-dot" style="background:#ef4444;"></span>**Unreachable**',
            unsafe_allow_html=True,
        )
        st.caption(f"`{API_BASE_URL}` — {health_data.get('error', 'unknown error')}")
        st.caption("Make sure the FastAPI backend is running.")

    st.caption(f"API base: `{API_BASE_URL}`")

    st.divider()

    st.header("📄 Knowledge Base")

    uploaded_files = st.file_uploader(
        "Upload documents",
        type=ALLOWED_EXTENSIONS,
        accept_multiple_files=True,
        help=f"PDF, TXT, DOCX or MD. Max {MAX_FILE_SIZE_MB} MB per file.",
    )

    if uploaded_files:
        if st.button("📥 Add to Knowledge Base", use_container_width=True, type="primary"):
            progress = st.progress(0, text="Starting...")
            total = len(uploaded_files)
            added_count = 0
            errors = []

            for idx, uploaded_file in enumerate(uploaded_files, start=1):
                size_mb = len(uploaded_file.getbuffer()) / (1024 * 1024)

                progress.progress(
                    idx / total,
                    text=f"Uploading {uploaded_file.name} ({idx}/{total})...",
                )

                if size_mb > MAX_FILE_SIZE_MB:
                    errors.append(f"{uploaded_file.name}: exceeds {MAX_FILE_SIZE_MB} MB limit")
                    continue

                response = upload_file(uploaded_file)

                if response is None:
                    errors.append(f"{uploaded_file.name}: could not reach backend")
                elif response.status_code == 200:
                    added_count += 1
                else:
                    try:
                        detail = response.json().get("detail", response.text)
                    except Exception:
                        detail = response.text
                    errors.append(f"{uploaded_file.name}: HTTP {response.status_code} — {detail}")

            progress.empty()

            if added_count:
                st.success(f"✅ Indexed {added_count} document(s) via the backend.")
                st.session_state.documents_loaded = False  # force refresh
            for err in errors:
                st.error(f"❌ {err}")

    st.divider()

    # ---- Knowledge base stats / document manager ----
    st.subheader("📊 Overview")

    if not st.session_state.documents_loaded:
        st.session_state.documents = list_documents()
        st.session_state.documents_loaded = True

    documents = st.session_state.documents

    col1, col2 = st.columns(2)
    with col1:
        total_chunks = sum(d.get("chunks", d.get("chunk_count", 0)) for d in documents) if documents else 0
        st.markdown(
            f'<div class="stat-card"><div style="font-size:1.4rem;font-weight:700;">{total_chunks}</div>'
            f'<div style="font-size:0.75rem;opacity:0.7;">Chunks</div></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div class="stat-card"><div style="font-size:1.4rem;font-weight:700;">{len(documents)}</div>'
            f'<div style="font-size:0.75rem;opacity:0.7;">Documents</div></div>',
            unsafe_allow_html=True,
        )

    st.write("")

    c1, c2 = st.columns([1, 1])
    with c1:
        if st.button("🔄 Refresh list", use_container_width=True):
            st.session_state.documents_loaded = False
            st.rerun()

    if documents:
        with st.expander("🗂️ Manage documents", expanded=False):
            for doc in documents:
                source = doc.get("source") or doc.get("filename") or doc.get("name", "Unknown")
                chunks = doc.get("chunks", doc.get("chunk_count", "—"))
                added_at = doc.get("added_at", doc.get("uploaded_at", ""))

                r1, r2 = st.columns([4, 1])
                with r1:
                    st.markdown(
                        f'<div class="doc-row"><strong>{source}</strong><br>'
                        f'{chunks} chunks{" · " + str(added_at) if added_at else ""}</div>',
                        unsafe_allow_html=True,
                    )
                with r2:
                    if st.button("🗑️", key=f"del_{source}", help=f"Delete {source}"):
                        response = delete_document(source)
                        if response is not None and response.status_code == 200:
                            st.success(f"Removed {source}")
                            st.session_state.documents_loaded = False
                            st.rerun()
                        else:
                            st.error("Delete failed — see backend logs / last error below.")
    else:
        st.caption("No documents indexed yet. Upload a file above to get started.")

    st.divider()

    # ---- Chat controls ----
    st.subheader("💬 Chat")

    c1, c2 = st.columns(2)
    with c1:
        if st.button("🧹 Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.session_id = str(uuid.uuid4())
            st.rerun()
    with c2:
        chat_export = "\n\n".join(
            f"**{m['role'].capitalize()}:** {m['content']}"
            for m in st.session_state.messages
        )
        st.download_button(
            "⬇️ Export",
            data=chat_export or "No messages yet.",
            file_name=f"chat_export_{dt.datetime.now().strftime('%Y%m%d_%H%M')}.md",
            mime="text/markdown",
            use_container_width=True,
        )

    st.caption(f"Session ID: `{st.session_state.session_id[:8]}…`")

    if st.session_state.last_error:
        st.error(f"Last error: {st.session_state.last_error}")


# ===========================================================
# Chat history render
# ===========================================================

if not st.session_state.messages:
    st.info(
        "👋 Upload a document in the sidebar, then ask a question below. "
        "Answers are generated by the FastAPI backend, grounded in your uploaded content."
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("📚 Sources", expanded=False):
                for src in message["sources"]:
                    name = src.get("source", src) if isinstance(src, dict) else src
                    st.markdown(f'<span class="source-chip">{name}</span>', unsafe_allow_html=True)
                for src in message["sources"]:
                    if isinstance(src, dict):
                        name = src.get("source", "Unknown")
                        preview = src.get("content") or src.get("text") or src.get("preview") or ""
                        if preview:
                            st.caption(f"**{name}** — {preview[:280]}{'…' if len(preview) > 280 else ''}")


# ===========================================================
# Chat input
# ===========================================================

question = st.chat_input("Ask a question about your documents...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not healthy:
            answer = "⚠️ Backend is unreachable. Please make sure the FastAPI server is running."
            st.error(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer, "sources": []})
        else:
            with st.spinner("Thinking..."):
                response = ask_question(question, session_id=st.session_state.session_id)

            if response is None:
                answer = "⚠️ Could not reach the backend. Please check your connection and try again."
                st.error(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer, "sources": []})

            elif response.status_code != 200:
                try:
                    detail = response.json().get("detail", response.text)
                except Exception:
                    detail = response.text
                answer = f"⚠️ Backend error (HTTP {response.status_code}): {detail}"
                st.error(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer, "sources": []})

            else:
                data = response.json()
                answer = data.get("answer") or data.get("response") or "No answer returned."
                sources = data.get("sources", [])

                st.markdown(answer)

                if sources:
                    with st.expander("📚 Sources", expanded=False):
                        for src in sources:
                            name = src.get("source", src) if isinstance(src, dict) else src
                            st.markdown(f'<span class="source-chip">{name}</span>', unsafe_allow_html=True)
                        for src in sources:
                            if isinstance(src, dict):
                                name = src.get("source", "Unknown")
                                preview = src.get("content") or src.get("text") or src.get("preview") or ""
                                if preview:
                                    st.caption(f"**{name}** — {preview[:280]}{'…' if len(preview) > 280 else ''}")

                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": sources}
                )