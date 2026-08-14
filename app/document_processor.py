"""
Handles turning uploaded files into clean, chunked LangChain Documents
ready to be embedded and stored in ChromaDB.
"""

import os
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from app.config import settings
from app.exceptions import DocumentProcessingError, InvalidFileError
from app.logger import logger


def validate_file(filename: str, file_size_bytes: int) -> str:
    """Validate extension and size before we ever touch the file. Returns the extension."""
    ext = os.path.splitext(filename)[1].lower()

    if ext not in settings.allowed_extensions:
        raise InvalidFileError(
            f"Unsupported file type '{ext}'. Allowed types: {', '.join(settings.allowed_extensions)}"
        )

    max_bytes = settings.max_file_size_mb * 1024 * 1024
    if file_size_bytes > max_bytes:
        raise InvalidFileError(
            f"File too large ({file_size_bytes / 1_048_576:.1f} MB). Max allowed is {settings.max_file_size_mb} MB."
        )

    if file_size_bytes == 0:
        raise InvalidFileError("Uploaded file is empty.")

    return ext


def load_document(file_path: str, ext: str) -> List[Document]:
    """Load a document into LangChain Document objects based on its extension."""
    try:
        if ext == ".pdf":
            from langchain_community.document_loaders import PyPDFLoader
            loader = PyPDFLoader(file_path)
        elif ext == ".docx":
            from langchain_community.document_loaders import Docx2txtLoader
            loader = Docx2txtLoader(file_path)
        elif ext == ".md":
            from langchain_community.document_loaders import UnstructuredMarkdownLoader
            loader = UnstructuredMarkdownLoader(file_path)
        else:  # .txt and anything else we treat as plain text
            from langchain_community.document_loaders import TextLoader
            loader = TextLoader(file_path, encoding="utf-8")

        documents = loader.load()

        if not documents:
            raise DocumentProcessingError("No extractable text was found in the document.")

        return documents

    except DocumentProcessingError:
        raise
    except Exception as exc:
        logger.error(f"Failed to load document '{file_path}': {exc}")
        raise DocumentProcessingError(f"Could not read file: {exc}")


def chunk_documents(documents: List[Document], source_name: str) -> List[Document]:
    """Split loaded documents into overlapping chunks and tag each with metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    try:
        chunks = splitter.split_documents(documents)
    except Exception as exc:
        logger.error(f"Failed to chunk document '{source_name}': {exc}")
        raise DocumentProcessingError(f"Failed to split document into chunks: {exc}")

    for i, chunk in enumerate(chunks):
        chunk.metadata["source"] = source_name
        chunk.metadata["chunk_index"] = i

    if not chunks:
        raise DocumentProcessingError("Document produced zero usable chunks after splitting.")

    logger.info(f"Chunked '{source_name}' into {len(chunks)} chunks")
    return chunks


def process_file(file_path: str, filename: str) -> List[Document]:
    """Full pipeline: load a saved file from disk and return ready-to-embed chunks."""
    ext = os.path.splitext(filename)[1].lower()
    raw_documents = load_document(file_path, ext)
    return chunk_documents(raw_documents, source_name=filename)
