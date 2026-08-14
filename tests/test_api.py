"""
Basic API tests.

These focus on request validation, auth, and error handling — the parts
that don't require a live OpenAI API key — so they can run in CI without
external credentials. Run with: pytest
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("API_KEY", "test-key")
os.environ.setdefault("OPENAI_API_KEY", "sk-test-placeholder")

from app.main import app  # noqa: E402
from app.config import settings  # noqa: E402

settings.api_key = "test-key"

client = TestClient(app)


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "service" in response.json()


def test_health_check_no_auth_required():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert "status" in body
    assert "document_count" in body


def test_chat_requires_api_key():
    response = client.post("/chat", json={"question": "What is RAG?"})
    assert response.status_code == 401


def test_chat_rejects_empty_question():
    response = client.post(
        "/chat",
        json={"question": ""},
        headers={"X-API-Key": "test-key"},
    )
    assert response.status_code == 422


def test_documents_list_requires_api_key():
    response = client.get("/documents")
    assert response.status_code == 401


def test_upload_rejects_unsupported_extension():
    response = client.post(
        "/documents/upload",
        headers={"X-API-Key": "test-key"},
        files={"file": ("malware.exe", b"fake-binary-content", "application/octet-stream")},
    )
    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["error"]["message"]


def test_upload_rejects_empty_file():
    response = client.post(
        "/documents/upload",
        headers={"X-API-Key": "test-key"},
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert response.status_code == 400
