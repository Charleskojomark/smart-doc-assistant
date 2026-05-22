"""
FastAPI backend for the Smart Document Assistant.

Endpoints:
  POST /upload  — Upload & ingest a PDF into Pinecone
  POST /ask     — Ask a question; returns answer + source citations
  GET  /health  — Health check
"""

import os
import uuid
import logging
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.config import validate_config, UPLOADS_DIR
from backend.ingestion import ingest_document
from backend.retrieval import ask_question

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Validate environment on startup
# ---------------------------------------------------------------------------
validate_config()

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Smart Document Assistant API",
    description="RAG-powered PDF chatbot. Upload a document, ask questions, get grounded answers.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class UploadResponse(BaseModel):
    doc_id: str = Field(..., description="Unique document ID (use in /ask requests)")
    filename: str
    chunks_stored: int
    message: str


class HistoryItem(BaseModel):
    question: str
    answer: str


class AskRequest(BaseModel):
    doc_id: str = Field(..., description="Document ID returned from /upload")
    question: str = Field(..., min_length=1, max_length=2000)
    history: Optional[List[HistoryItem]] = Field(default=[], description="Conversation history")


class SourceChunk(BaseModel):
    text: str
    page: str
    chunk_index: int


class AskResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]
    doc_id: str
    question: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", tags=["System"])
async def health_check():
    return {"status": "ok", "service": "doc-assistant"}


@app.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Documents"],
    summary="Upload and ingest a PDF document",
)
async def upload_document(file: UploadFile = File(...)):
    # Validate file type
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are accepted. Please upload a .pdf file.",
        )

    # Validate file size (max 50MB)
    contents = await file.read()
    if len(contents) > 50 * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File too large. Maximum size is 50MB.",
        )

    if len(contents) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    # Save to disk
    doc_id = str(uuid.uuid4())[:8]
    safe_name = Path(file.filename).stem[:50]
    save_path = os.path.join(UPLOADS_DIR, f"{doc_id}_{safe_name}.pdf")

    with open(save_path, "wb") as f:
        f.write(contents)

    logger.info(f"Saved upload: {save_path} ({len(contents)} bytes)")

    # Ingest into Pinecone
    try:
        chunks = ingest_document(file_path=save_path, doc_id=doc_id)
        logger.info(f"Ingested {chunks} chunks for doc_id={doc_id}")
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))
    except Exception as e:
        logger.exception("Ingestion failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Ingestion error: {str(e)}",
        )

    return UploadResponse(
        doc_id=doc_id,
        filename=file.filename,
        chunks_stored=chunks,
        message=f"Document ingested successfully into Pinecone. Use doc_id='{doc_id}' to ask questions.",
    )


@app.post(
    "/ask",
    response_model=AskResponse,
    tags=["Chat"],
    summary="Ask a question about an uploaded document",
)
async def ask(request: AskRequest):
    if not request.question.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Question cannot be empty.",
        )

    history = [h.model_dump() for h in request.history] if request.history else []

    try:
        result = ask_question(
            doc_id=request.doc_id,
            question=request.question,
            history=history,
        )
    except Exception as e:
        logger.exception("Question answering failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error generating answer: {str(e)}",
        )

    if not result.get("sources"):
        logger.warning(f"No sources found for doc_id={request.doc_id}. Index may be empty.")

    return AskResponse(
        answer=result["answer"],
        sources=[SourceChunk(**s) for s in result["sources"]],
        doc_id=request.doc_id,
        question=request.question,
    )
