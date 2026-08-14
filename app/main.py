"""
Production RAG Chatbot — FastAPI entrypoint.

Run locally with:
    uvicorn app.main:app --reload

Interactive docs available at /docs once running.
"""

import os
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI, UploadFile, File, Depends, Request
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.auth import verify_api_key
from app.logger import logger
from app.exceptions import (
    RAGChatbotError,
    rag_chatbot_exception_handler,
    unhandled_exception_handler,
)
from app.models import (
    ChatRequest,
    ChatResponse,
    SourceChunk,
    UploadResponse,
    DocumentListResponse,
    DocumentInfo,
    DeleteResponse,
    HealthResponse,
)
from app.document_processor import validate_file, process_file
from app.vector_store import get_vector_store
from app.rag_chain import get_chatbot


@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs(settings.upload_dir, exist_ok=True)
    os.makedirs(settings.chroma_persist_dir, exist_ok=True)
    logger.info(f"Starting {settings.app_name} v{settings.app_version} ({settings.environment})")
    # Warm up the vector store connection at startup rather than on first request
    try:
        get_vector_store()
    except Exception as exc:
        logger.error(f"Startup warning: vector store did not initialize cleanly: {exc}")
    yield
    logger.info("Shutting down RAG Chatbot service")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "A production-style Retrieval-Augmented Generation chatbot backend. "
        "Upload documents to build a knowledge base, then chat with it — answers "
        "are grounded in your own data with source citations."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_exception_handler(RAGChatbotError, rag_chatbot_exception_handler)
app.add_exception_handler(Exception, unhandled_exception_handler)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = int((time.perf_counter() - start) * 1000)
    logger.info(f"{request.method} {request.url.path} -> {response.status_code} ({duration_ms}ms)")
    return response


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Public health check — no API key required. Useful for load balancers / uptime monitors."""
    try:
        store = get_vector_store()
        doc_count = store.total_chunk_count()
        connected = True
    except Exception:
        doc_count = 0
        connected = False

    return HealthResponse(
        status="ok" if connected else "degraded",
        app_version=settings.app_version,
        environment=settings.environment,
        vector_store_connected=connected,
        document_count=doc_count,
        timestamp=datetime.utcnow(),
    )


# ---------------------------------------------------------------------------
# Document management
# ---------------------------------------------------------------------------

@app.post(
    "/documents/upload",
    response_model=UploadResponse,
    tags=["Documents"],
    dependencies=[Depends(verify_api_key)],
)
async def upload_document(file: UploadFile = File(...)):
    """Upload a document (.pdf, .txt, .docx, .md) to add it to the knowledge base."""
    contents = await file.read()
    ext = validate_file(file.filename, len(contents))

    safe_name = f"{uuid.uuid4().hex}{ext}"
    saved_path = os.path.join(settings.upload_dir, safe_name)

    with open(saved_path, "wb") as f:
        f.write(contents)

    try:
        chunks = process_file(saved_path, filename=file.filename)
        store = get_vector_store()
        added = store.add_documents(chunks)
    finally:
        # We only need the file on disk long enough to parse it
        if os.path.exists(saved_path):
            os.remove(saved_path)

    return UploadResponse(
        filename=file.filename,
        chunks_added=added,
        message=f"Successfully indexed '{file.filename}' into the knowledge base.",
    )


@app.get(
    "/documents",
    response_model=DocumentListResponse,
    tags=["Documents"],
    dependencies=[Depends(verify_api_key)],
)
async def list_documents():
    """List every source document currently in the knowledge base, with chunk counts."""
    store = get_vector_store()
    counts = store.list_documents()
    documents = [DocumentInfo(source=src, chunk_count=n) for src, n in sorted(counts.items())]
    return DocumentListResponse(documents=documents, total_chunks=sum(counts.values()))


@app.delete(
    "/documents/{source_name}",
    response_model=DeleteResponse,
    tags=["Documents"],
    dependencies=[Depends(verify_api_key)],
)
async def delete_document(source_name: str):
    """Remove a document (and all its chunks) from the knowledge base by filename."""
    store = get_vector_store()
    deleted = store.delete_by_source(source_name)
    return DeleteResponse(
        source=source_name,
        chunks_deleted=deleted,
        message=(
            f"Removed {deleted} chunks for '{source_name}'."
            if deleted
            else f"No chunks found for '{source_name}' — nothing to delete."
        ),
    )


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------

@app.post(
    "/chat",
    response_model=ChatResponse,
    tags=["Chat"],
    dependencies=[Depends(verify_api_key)],
)
async def chat(request: ChatRequest):
    """Ask a question. Pass the returned `session_id` back on follow-up questions
    to keep conversational context."""
    start = time.perf_counter()
    chatbot = get_chatbot()
    answer, session_id, docs = chatbot.ask(request.question, request.session_id)
    duration_ms = int((time.perf_counter() - start) * 1000)

    sources = [
        SourceChunk(
            source=d.metadata.get("source", "unknown"),
            chunk_preview=(d.page_content[:200] + "...") if len(d.page_content) > 200 else d.page_content,
        )
        for d in docs
    ]

    return ChatResponse(
        answer=answer,
        session_id=session_id,
        sources=sources,
        response_time_ms=duration_ms,
    )


@app.get("/", tags=["Health"])
async def root():
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/health",
    }
