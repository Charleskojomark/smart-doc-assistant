"""
Streamlit frontend for the Smart Document Assistant.
"""

import streamlit as st
import requests
import time

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BACKEND_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Smart Document Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — dark premium theme
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);
        color: #e2e8f0;
    }

    section[data-testid="stSidebar"] {
        background: rgba(255,255,255,0.04);
        border-right: 1px solid rgba(255,255,255,0.08);
    }

    .main-header {
        background: linear-gradient(90deg, #6366f1, #a855f7, #ec4899);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.4rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .sub-header {
        color: #94a3b8;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }

    .chat-user {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        color: white;
        border-radius: 18px 18px 4px 18px;
        padding: 12px 18px;
        margin: 8px 0 8px 20%;
        box-shadow: 0 4px 15px rgba(99,102,241,0.3);
        font-size: 0.95rem;
        line-height: 1.5;
    }

    .chat-assistant {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.1);
        color: #e2e8f0;
        border-radius: 18px 18px 18px 4px;
        padding: 12px 18px;
        margin: 8px 20% 8px 0;
        font-size: 0.95rem;
        line-height: 1.6;
        backdrop-filter: blur(10px);
    }

    .source-card {
        background: rgba(99,102,241,0.08);
        border: 1px solid rgba(99,102,241,0.25);
        border-left: 3px solid #6366f1;
        border-radius: 8px;
        padding: 10px 14px;
        margin: 6px 0;
        font-size: 0.82rem;
        color: #94a3b8;
        font-style: italic;
        line-height: 1.5;
    }

    .source-label {
        font-size: 0.72rem;
        font-weight: 600;
        color: #6366f1;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 4px;
    }

    .status-pill {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }

    .status-ready {
        background: rgba(34,197,94,0.15);
        color: #4ade80;
        border: 1px solid rgba(34,197,94,0.3);
    }

    .status-waiting {
        background: rgba(250,204,21,0.1);
        color: #fbbf24;
        border: 1px solid rgba(250,204,21,0.3);
    }

    .doc-id-badge {
        font-family: 'Courier New', monospace;
        background: rgba(99,102,241,0.15);
        border: 1px solid rgba(99,102,241,0.3);
        color: #a5b4fc;
        padding: 2px 8px;
        border-radius: 6px;
        font-size: 0.85rem;
    }

    div.stButton > button {
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
        font-size: 0.9rem;
        transition: all 0.2s ease;
        width: 100%;
    }

    div.stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 8px 25px rgba(99,102,241,0.4);
    }

    .stFileUploader {
        background: rgba(255,255,255,0.03);
        border: 2px dashed rgba(99,102,241,0.4);
        border-radius: 12px;
        padding: 8px;
    }

    hr {
        border-color: rgba(255,255,255,0.08);
    }

    .empty-state {
        text-align: center;
        padding: 60px 20px;
        color: #475569;
    }

    .empty-state .icon { font-size: 3rem; margin-bottom: 1rem; }
    .empty-state p { font-size: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "doc_id" not in st.session_state:
    st.session_state.doc_id = None
if "doc_name" not in st.session_state:
    st.session_state.doc_name = None
if "chunks_stored" not in st.session_state:
    st.session_state.chunks_stored = 0

# ---------------------------------------------------------------------------
# Sidebar — Document Upload
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🧠 Doc Assistant")
    st.markdown("---")

    st.markdown("### 📄 Upload Document")
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Max 50MB. Your document will be ingested into Pinecone.",
    )

    if uploaded_file:
        if st.button("🚀 Ingest Document", use_container_width=True):
            with st.spinner("Uploading & embedding into Pinecone…"):
                try:
                    resp = requests.post(
                        f"{BACKEND_URL}/upload",
                        files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
                        timeout=300,
                    )
                    if resp.status_code == 201:
                        data = resp.json()
                        st.session_state.doc_id = data["doc_id"]
                        st.session_state.doc_name = data["filename"]
                        st.session_state.chunks_stored = data["chunks_stored"]
                        st.session_state.messages = []  # Reset chat for new doc
                        st.success(f"✅ Ingested {data['chunks_stored']} chunks!")
                    else:
                        detail = resp.json().get("detail", resp.text)
                        st.error(f"❌ Upload failed: {detail}")
                except requests.exceptions.ConnectionError:
                    st.error("❌ Cannot reach the backend. Is the FastAPI server running on port 8000?")
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

    st.markdown("---")

    # Document status
    if st.session_state.doc_id:
        st.markdown("### 📋 Active Document")
        st.markdown(f"**{st.session_state.doc_name}**")
        st.markdown(
            f"ID: <span class='doc-id-badge'>{st.session_state.doc_id}</span>",
            unsafe_allow_html=True,
        )
        st.markdown(f"Chunks in Pinecone: **{st.session_state.chunks_stored}**")
        st.markdown(
            "<span class='status-pill status-ready'>● Ready</span>",
            unsafe_allow_html=True,
        )

        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    else:
        st.markdown(
            "<span class='status-pill status-waiting'>● No document loaded</span>",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown(
        """
        <div style="color:#475569; font-size:0.75rem; line-height:1.6;">
        <b>Stack</b><br>
        LLM: Groq LLaMA 3.3 70B<br>
        Embeddings: HuggingFace API<br>
        Vector DB: Pinecone<br>
        Loader: LlamaIndex<br>
        Chain: LangChain RAG
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Main — Chat interface
# ---------------------------------------------------------------------------
st.markdown("<h1 class='main-header'>Smart Document Assistant</h1>", unsafe_allow_html=True)
st.markdown(
    "<p class='sub-header'>Upload a PDF, ask anything — every answer is grounded in your document.</p>",
    unsafe_allow_html=True,
)

# Chat history
chat_container = st.container()
with chat_container:
    if not st.session_state.messages:
        st.markdown(
            """
            <div class='empty-state'>
                <div class='icon'>📂</div>
                <p>Upload a PDF in the sidebar to get started.<br>
                Ask anything about your document and I'll cite my sources.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                st.markdown(
                    f"<div class='chat-user'>🙋 {msg['content']}</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"<div class='chat-assistant'>🤖 {msg['content']}</div>",
                    unsafe_allow_html=True,
                )
                # Show grounded source citations
                if msg.get("sources"):
                    with st.expander(f"📎 {len(msg['sources'])} source excerpt(s) used", expanded=False):
                        for i, src in enumerate(msg["sources"], 1):
                            st.markdown(
                                f"""
                                <div class='source-card'>
                                    <div class='source-label'>Source {i} · Page {src['page']} · Chunk #{src['chunk_index']}</div>
                                    {src['text']}
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

# Chat input
if prompt := st.chat_input(
    "Ask a question about your document…",
    disabled=not st.session_state.doc_id,
):
    if not st.session_state.doc_id:
        st.warning("Please upload a document first.")
    else:
        # Add user message to history
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Build history payload (exclude the just-added user message)
        history_payload = []
        completed = [m for m in st.session_state.messages[:-1] if m.get("answer")]
        # Build pairs from messages
        history_pairs = []
        msgs = st.session_state.messages[:-1]
        i = 0
        while i < len(msgs) - 1:
            if msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "assistant":
                history_pairs.append({
                    "question": msgs[i]["content"],
                    "answer": msgs[i + 1]["content"],
                })
                i += 2
            else:
                i += 1

        with st.spinner("Thinking…"):
            try:
                resp = requests.post(
                    f"{BACKEND_URL}/ask",
                    json={
                        "doc_id": st.session_state.doc_id,
                        "question": prompt,
                        "history": history_pairs,
                    },
                    timeout=120,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    answer = data["answer"]
                    sources = data["sources"]
                else:
                    detail = resp.json().get("detail", resp.text)
                    answer = f"⚠️ Error from backend: {detail}"
                    sources = []
            except requests.exceptions.ConnectionError:
                answer = "⚠️ Cannot reach the backend server. Make sure FastAPI is running."
                sources = []
            except Exception as e:
                answer = f"⚠️ Unexpected error: {str(e)}"
                sources = []

        # Save assistant reply
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
        })
        st.rerun()
