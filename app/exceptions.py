"""
Custom exceptions and centralized error handling.

Keeping error handling in one place means every endpoint returns a
consistent, predictable JSON error shape instead of leaking stack traces.
"""

from fastapi import Request, status
from fastapi.responses import JSONResponse

from app.logger import logger


class RAGChatbotError(Exception):
    """Base exception for all application-specific errors."""

    def __init__(self, message: str, status_code: int = status.HTTP_400_BAD_REQUEST):
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class DocumentProcessingError(RAGChatbotError):
    """Raised when a document fails to load, parse, or chunk."""

    def __init__(self, message: str):
        super().__init__(message, status_code=status.HTTP_422_UNPROCESSABLE_ENTITY)


class VectorStoreError(RAGChatbotError):
    """Raised when ChromaDB read/write operations fail."""

    def __init__(self, message: str):
        super().__init__(message, status_code=status.HTTP_500_INTERNAL_SERVER_ERROR)


class RAGChainError(RAGChatbotError):
    """Raised when the retrieval-augmented generation pipeline fails."""

    def __init__(self, message: str):
        super().__init__(message, status_code=status.HTTP_502_BAD_GATEWAY)


class InvalidFileError(RAGChatbotError):
    """Raised when an uploaded file is missing, empty, too large, or unsupported."""

    def __init__(self, message: str):
        super().__init__(message, status_code=status.HTTP_400_BAD_REQUEST)


def _error_response(status_code: int, message: str, error_type: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"type": error_type, "message": message}},
    )


async def rag_chatbot_exception_handler(request: Request, exc: RAGChatbotError) -> JSONResponse:
    logger.error(f"[{request.method} {request.url.path}] {exc.__class__.__name__}: {exc.message}")
    return _error_response(exc.status_code, exc.message, exc.__class__.__name__)


async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception(f"[{request.method} {request.url.path}] Unhandled exception: {exc}")
    return _error_response(
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        "An unexpected error occurred. Please try again or contact support.",
        "InternalServerError",
    )
