<div align="center">

# 🧠 Smart Document Assistant

**RAG-powered PDF chatbot — ask anything about your documents, get grounded answers with source citations.**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io)
[![LangChain](https://img.shields.io/badge/LangChain-1.x-1C3C3C?style=flat)](https://langchain.com)
[![Pinecone](https://img.shields.io/badge/Pinecone-Serverless-000000?style=flat)](https://pinecone.io)
[![Groq](https://img.shields.io/badge/Groq-LLaMA_3.3_70B-F55036?style=flat)](https://groq.com)
[![uv](https://img.shields.io/badge/uv-package_manager-DE5FE9?style=flat)](https://docs.astral.sh/uv)

![Demo](https://img.shields.io/badge/status-working-brightgreen)

</div>

---

## What It Does

Upload any PDF → ask questions in plain English → get accurate answers **grounded in your document** with the exact source excerpts cited.

Built as a portfolio-grade RAG (Retrieval-Augmented Generation) system, not a toy. Every design decision is deliberate and documented.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Streamlit Frontend                           │
│   File Upload  ──►  POST /upload      Chat Input ──►  POST /ask    │
└────────────────────────────┬──────────────────────────┬────────────┘
                             │                          │
                    ┌────────▼────────┐        ┌───────▼────────┐
                    │  Ingestion      │        │  Retrieval     │
                    │                 │        │                │
                    │ LlamaIndex      │        │ Clean Query    │
                    │ (load + chunk   │        │ (strip greeting│
                    │  512t / 50 ovlp)│        │  before embed) │
                    │       ↓         │        │       ↓        │
                    │ Pinecone Infer. │        │ Pinecone Infer.│
                    │ API (embed)     │        │ API (embed)    │
                    │       ↓         │        │       ↓        │
                    │ Pinecone DB     │        │ Pinecone DB    │
                    │ (store vectors) │        │ (top-6 chunks) │
                    └─────────────────┘        │       ↓        │
                                               │ Groq LLaMA 3.3 │
                                               │ (generate ans) │
                                               │       ↓        │
                                               │ Answer + Sources│
                                               └────────────────┘
```

---

## Tech Stack

| Layer | Technology | Role |
|-------|-----------|------|
| **LLM** | [Groq](https://groq.com) — LLaMA 3.3 70B | Fast, free inference for answer generation |
| **Embeddings** | [Pinecone Inference API](https://docs.pinecone.io/guides/inference/understanding-inference) — `multilingual-e5-large` | Cloud embedding (1024-dim), no local compute |
| **Vector DB** | [Pinecone Serverless](https://pinecone.io) | Stores and searches document chunks by semantic similarity |
| **Doc Loader** | [LlamaIndex](https://llamaindex.ai) `SimpleDirectoryReader` | Loads PDFs, extracts and chunks text |
| **RAG Chain** | [LangChain](https://langchain.com) LCEL | Connects retriever → prompt → LLM |
| **API** | [FastAPI](https://fastapi.tiangolo.com) + Uvicorn | Production-grade async REST API |
| **Frontend** | [Streamlit](https://streamlit.io) | Chat UI with session state |
| **Packaging** | [uv](https://docs.astral.sh/uv) | Fast Python package manager |

---

## Chunking Strategy

> **Why 512 tokens with 50 overlap?**

- **512 tokens** — large enough to capture a complete idea or paragraph; small enough that each chunk represents a distinct, searchable concept. Smaller chunks (256) lose context; larger chunks (1024) dilute relevance scores.
- **50-token overlap** — prevents information loss at chunk boundaries. Without overlap, a sentence split across two chunks can be retrieved partially, breaking meaning.
- **Top-6 retrieval** — broad questions ("what is this about?") need more context; specific questions are still precise with 6 chunks.

---

## Key Engineering Decisions

### ✅ Source citations on every answer
Every response shows the exact document excerpt that was used to generate it. This is *grounded generation* — the industry standard for preventing hallucinations in enterprise RAG systems.

### ✅ Query cleaning before embedding
Greetings like "Hi, what is this about?" are stripped to "what is this about?" before embedding. Conversational filler dilutes the semantic vector and causes the retriever to find irrelevant chunks.

### ✅ Pinecone namespaces per document
Each uploaded document gets its own namespace in Pinecone. Multiple documents can coexist in the same index without mixing — queries only search the active document's namespace.

### ✅ `passage` vs `query` embedding input types
Pinecone's `multilingual-e5-large` supports asymmetric search:
- Document chunks are embedded with `input_type="passage"`
- Search queries are embedded with `input_type="query"`

This produces better retrieval than using the same embedding type for both — the model was specifically trained for this asymmetry.

### ✅ Conversation history in context
The last 4 exchanges are prepended to each new question, enabling follow-up questions ("tell me more", "what about X?") without losing context.

### ✅ API keys via `.env` only
No keys hardcoded anywhere. `.gitignore` prevents `.env` from being committed. Validated at startup — the server refuses to start with missing keys.

---

## Setup

### Prerequisites
- [uv](https://docs.astral.sh/uv/getting-started/installation/) installed
- API keys for [Groq](https://console.groq.com) (free), [Pinecone](https://app.pinecone.io) (free), and [HuggingFace](https://huggingface.co/settings/tokens) (optional)

### 1. Clone
```bash
git clone https://github.com/Charleskojomark/smart-doc-assistant.git
cd smart-doc-assistant
```

### 2. Configure `.env`
```bash
cp .env.example .env
# Fill in your keys:
```

```env
GROQ_API_KEY=gsk_...
PINECONE_API_KEY=pcsk_...
HF_TOKEN=hf_...   # optional
```

### 3. Install dependencies
```bash
uv sync
```

### 4. Run the backend
```bash
uv run uvicorn backend.main:app --reload --port 8000
```

### 5. Run the frontend *(new terminal)*
```bash
uv run streamlit run frontend/app.py --server.port 8501
```

Open **http://localhost:8501** — upload a PDF and start chatting.

---

## API Reference

Interactive docs: **http://localhost:8000/docs**

### `POST /upload`
Upload and ingest a PDF document.

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@document.pdf"
```

```json
{
  "doc_id": "a1b2c3d4",
  "filename": "document.pdf",
  "chunks_stored": 77,
  "message": "Document ingested successfully into Pinecone."
}
```

### `POST /ask`
Ask a question about an uploaded document.

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "doc_id": "a1b2c3d4",
    "question": "What are the main topics covered?",
    "history": []
  }'
```

```json
{
  "answer": "The document covers...",
  "sources": [
    {
      "text": "...exact excerpt from page 1...",
      "page": "1",
      "chunk_index": 0
    }
  ],
  "doc_id": "a1b2c3d4",
  "question": "What are the main topics covered?"
}
```

### `GET /health`
```bash
curl http://localhost:8000/health
# {"status": "ok", "service": "doc-assistant"}
```

---

## Error Handling

| Scenario | HTTP Code | Response |
|----------|-----------|----------|
| Non-PDF file uploaded | `400` | "Only PDF files are accepted" |
| Empty file | `400` | "Uploaded file is empty" |
| File > 50MB | `400` | "Maximum size is 50MB" |
| Empty question | `422` | Pydantic validation error |
| Ingestion failure | `500` | Error detail |
| LLM timeout | `500` | Error detail |

---

## Running Tests

```bash
# Start backend first, then:
uv run pytest tests/test_api.py -v
```

Tests cover: health check, PDF upload, non-PDF rejection, empty file rejection, question answering, conversation history, and empty question validation.

---

## Project Structure

```
smart-doc-assistant/
├── .env.example            # Template — copy to .env
├── .gitignore              # .env and uploads excluded
├── pyproject.toml          # uv project manifest
├── README.md
│
├── backend/
│   ├── __init__.py
│   ├── config.py           # Env vars, constants, startup validation
│   ├── ingestion.py        # PDF → chunk → embed → Pinecone
│   ├── retrieval.py        # Query clean → retrieve → Groq → answer
│   └── main.py             # FastAPI app (POST /upload, POST /ask, GET /health)
│
├── frontend/
│   └── app.py              # Streamlit chat UI
│
├── uploads/                # Temp PDF storage (gitignored)
└── tests/
    └── test_api.py         # API smoke tests
```

---

## What Hirers Look For — Checklist

- [x] Proper chunking strategy with justification (512t / 50 overlap — documented above)
- [x] Source citations on every answer (grounded generation)
- [x] No API keys in code — `.env` only, `.gitignore` enforced
- [x] Real README with architecture diagram and setup instructions
- [x] Error handling — 400/422/500 with meaningful messages
- [x] Conversation history across messages (stateful chat)
- [x] Query cleaning (greeting stripping before semantic search)
- [x] Passage vs query embedding distinction
- [x] Re-ingestion support (namespace cleared before re-upload)

---

<div align="center">
Built with LangChain · LlamaIndex · Pinecone · Groq · FastAPI · Streamlit
</div>
