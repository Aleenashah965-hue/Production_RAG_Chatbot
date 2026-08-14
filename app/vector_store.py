"""
Wraps ChromaDB (via LangChain) for persistent vector storage.

This keeps all Chroma-specific logic in one place, so the rest of the app
just calls simple methods like `add_documents` or `similarity_search`.
"""

import os
from typing import List, Dict

from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document

from app.config import settings
from app.exceptions import VectorStoreError
from app.logger import logger


class VectorStoreManager:
    def __init__(self):
        os.makedirs(settings.chroma_persist_dir, exist_ok=True)

        try:
            self.embeddings = GoogleGenerativeAIEmbeddings(
                model=settings.embedding_model,
                google_api_key=settings.google_api_key,

            )
            self.store = Chroma(
                collection_name=settings.collection_name,
                embedding_function=self.embeddings,
                persist_directory=settings.chroma_persist_dir,
            )
            logger.info(
                f"Connected to ChromaDB at '{settings.chroma_persist_dir}' "
                f"(collection: '{settings.collection_name}')"
            )
        except Exception as exc:
            logger.error(f"Failed to initialize ChromaDB: {exc}")
            raise VectorStoreError(f"Could not initialize vector store: {exc}")

    def add_documents(self, chunks: List[Document]) -> int:
        try:
            ids = [f"{c.metadata['source']}::{c.metadata['chunk_index']}" for c in chunks]
            self.store.add_documents(documents=chunks, ids=ids)
            logger.info(f"Added {len(chunks)} chunks to the vector store")
            return len(chunks)
        except Exception as exc:
            logger.error(f"Failed to add documents to vector store: {exc}")
            raise VectorStoreError(f"Could not store document embeddings: {exc}")

    def similarity_search(self, query: str, k: int = None) -> List[Document]:
        k = k or settings.retrieval_k
        try:
            return self.store.similarity_search(query, k=k)
        except Exception as exc:
            logger.error(f"Similarity search failed: {exc}")
            raise VectorStoreError(f"Retrieval failed: {exc}")

    def list_documents(self) -> Dict[str, int]:
        """Return {source_filename: chunk_count} for everything in the store."""
        try:
            data = self.store.get(include=["metadatas"])
            counts: Dict[str, int] = {}
            for meta in data.get("metadatas", []):
                source = meta.get("source", "unknown")
                counts[source] = counts.get(source, 0) + 1
            return counts
        except Exception as exc:
            logger.error(f"Failed to list documents: {exc}")
            raise VectorStoreError(f"Could not list documents: {exc}")

    def delete_by_source(self, source: str) -> int:
        try:
            data = self.store.get(where={"source": source}, include=[])
            ids = data.get("ids", [])
            if not ids:
                return 0
            self.store.delete(ids=ids)
            logger.info(f"Deleted {len(ids)} chunks for source '{source}'")
            return len(ids)
        except Exception as exc:
            logger.error(f"Failed to delete source '{source}': {exc}")
            raise VectorStoreError(f"Could not delete document: {exc}")

    def total_chunk_count(self) -> int:
        try:
            return self.store._collection.count()
        except Exception:
            return sum(self.list_documents().values())


# Singleton instance shared across the app (initialized on first import / app startup)
vector_store_manager: VectorStoreManager | None = None


def get_vector_store() -> VectorStoreManager:
    global vector_store_manager
    if vector_store_manager is None:
        vector_store_manager = VectorStoreManager()
    return vector_store_manager
