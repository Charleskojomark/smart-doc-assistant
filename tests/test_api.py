"""
API smoke tests for the Smart Document Assistant.

Run with:
    uv run pytest tests/test_api.py -v
"""

import io
import os
import time

import httpx
import pytest

BASE_URL = "http://localhost:8000"
TIMEOUT = 180  # seconds — HF API can be slow on cold start


@pytest.fixture(scope="session")
def client():
    return httpx.Client(base_url=BASE_URL, timeout=TIMEOUT)


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def minimal_pdf_bytes():
    """Create a minimal valid PDF in memory."""
    pdf_content = b"""%PDF-1.4
1 0 obj<</Type /Catalog /Pages 2 0 R>>endobj
2 0 obj<</Type /Pages /Kids [3 0 R] /Count 1>>endobj
3 0 obj<</Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]
/Contents 4 0 R /Resources <</Font <</F1 5 0 R>>>>>>endobj
4 0 obj<</Length 120>>stream
BT /F1 12 Tf 72 720 Td
(FastAPI is a modern web framework for Python.) Tj
0 -20 Td
(It is used to build high-performance APIs quickly.) Tj
ET
endstream endobj
5 0 obj<</Type /Font /Subtype /Type1 /BaseFont /Helvetica>>endobj
xref
0 6
0000000000 65535 f
0000000009 00000 n
0000000058 00000 n
0000000115 00000 n
0000000266 00000 n
0000000436 00000 n
trailer<</Size 6 /Root 1 0 R>>
startxref
534
%%EOF"""
    return pdf_content


@pytest.fixture(scope="session")
def doc_id(client, minimal_pdf_bytes):
    """Upload a test PDF and return the doc_id."""
    resp = client.post(
        "/upload",
        files={"file": ("test_doc.pdf", io.BytesIO(minimal_pdf_bytes), "application/pdf")},
    )
    assert resp.status_code == 201, f"Upload failed: {resp.text}"
    data = resp.json()
    assert "doc_id" in data
    assert data["chunks_stored"] > 0
    return data["doc_id"]


def test_upload_rejects_non_pdf(client):
    resp = client.post(
        "/upload",
        files={"file": ("notes.txt", io.BytesIO(b"hello world"), "text/plain")},
    )
    assert resp.status_code == 400


def test_upload_rejects_empty_file(client):
    resp = client.post(
        "/upload",
        files={"file": ("empty.pdf", io.BytesIO(b""), "application/pdf")},
    )
    assert resp.status_code == 400


# ---------------------------------------------------------------------------
# Ask
# ---------------------------------------------------------------------------

def test_ask_returns_answer(client, doc_id):
    resp = client.post(
        "/ask",
        json={"doc_id": doc_id, "question": "What is FastAPI?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "answer" in data
    assert len(data["answer"]) > 10
    assert "sources" in data


def test_ask_returns_sources(client, doc_id):
    resp = client.post(
        "/ask",
        json={"doc_id": doc_id, "question": "What does this document discuss?"},
    )
    assert resp.status_code == 200
    data = resp.json()
    # Sources should be present
    assert isinstance(data["sources"], list)


def test_ask_with_history(client, doc_id):
    history = [{"question": "What is FastAPI?", "answer": "A web framework."}]
    resp = client.post(
        "/ask",
        json={
            "doc_id": doc_id,
            "question": "Tell me more about it.",
            "history": history,
        },
    )
    assert resp.status_code == 200
    assert "answer" in resp.json()


def test_ask_rejects_empty_question(client, doc_id):
    resp = client.post(
        "/ask",
        json={"doc_id": doc_id, "question": ""},
    )
    # Pydantic min_length=1 → 422
    assert resp.status_code in (400, 422)
