"""
Centralized application configuration.

All settings are loaded from environment variables (or a local .env file).
Never hardcode secrets — copy `.env.example` to `.env` and fill in your values.
"""

from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- General ---
    app_name: str = "Production RAG Chatbot"
    app_version: str = "1.0.0"
    environment: str = "development"  # development | staging | production

    # --- Security ---
    api_key: str = "change-me-in-production"  # required in the `X-API-Key` header

    # --- LLM / Embeddings (OpenAI via LangChain) ---
    google_api_key: str = ""
    embedding_model: str = "gemini-embedding-001"
    chat_model: str = "gemini-2.5-flash"

    # --- Vector store (ChromaDB) ---
    chroma_persist_dir: str = "./data/chroma_db"
    collection_name: str = "knowledge_base"

    # --- Chunking ---
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # --- Retrieval ---
    retrieval_k: int = 4

    # --- Uploads ---
    upload_dir: str = "./data/uploads"
    max_file_size_mb: int = 20
    allowed_extensions: List[str] = [".pdf", ".txt", ".docx", ".md"]

    # --- CORS ---
    cors_origins: List[str] = ["*"]

    # --- Logging ---
    log_level: str = "INFO"
    log_file: str = "./logs/app.log"

    # --- Chat memory ---
    max_history_turns: int = 10  # how many past turns to keep per session


settings = Settings()
