"""Pydantic schemas for request validation and response serialization."""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000, description="The user's question")
    session_id: Optional[str] = Field(
        default=None, description="Conversation/session ID for follow-up context. Omit to start a new session."
    )


class SourceChunk(BaseModel):
    source: str
    chunk_preview: str
    score: Optional[float] = None


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    sources: List[SourceChunk] = []
    response_time_ms: int


class UploadResponse(BaseModel):
    filename: str
    chunks_added: int
    message: str


class DocumentInfo(BaseModel):
    source: str
    chunk_count: int


class DocumentListResponse(BaseModel):
    documents: List[DocumentInfo]
    total_chunks: int


class DeleteResponse(BaseModel):
    source: str
    chunks_deleted: int
    message: str


class HealthResponse(BaseModel):
    status: str
    app_version: str
    environment: str
    vector_store_connected: bool
    document_count: int
    timestamp: datetime


class ErrorDetail(BaseModel):
    type: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorDetail
