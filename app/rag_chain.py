"""
The core RAG pipeline: retrieves relevant chunks from ChromaDB and asks
the LLM to answer using only that context, while keeping a short rolling
chat history per session so users can ask natural follow-up questions.
"""

import uuid
from typing import Dict, List, Tuple

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage

from app.config import settings
from app.exceptions import RAGChainError
from app.logger import logger
from app.vector_store import get_vector_store

SYSTEM_PROMPT = (
    "You are a helpful, precise assistant that answers questions using ONLY the "
    "provided context from the knowledge base. If the context does not contain "
    "enough information to answer confidently, say so honestly instead of guessing. "
    "Keep answers clear and concise, and do not fabricate sources."
)


class SessionStore:
    """A minimal in-memory chat history store, keyed by session_id.

    In a real production deployment this would be backed by Redis or a
    database so history survives restarts and scales across workers.
    """

    def __init__(self):
        self._sessions: Dict[str, List[BaseMessage]] = {}

    def get(self, session_id: str) -> List[BaseMessage]:
        return self._sessions.get(session_id, [])

    def append(self, session_id: str, human: str, ai: str) -> None:
        history = self._sessions.setdefault(session_id, [])
        history.append(HumanMessage(content=human))
        history.append(AIMessage(content=ai))
        # Trim to the configured max number of turns (2 messages per turn)
        max_messages = settings.max_history_turns * 2
        if len(history) > max_messages:
            self._sessions[session_id] = history[-max_messages:]


session_store = SessionStore()


class RAGChatbot:
    def __init__(self):
        try:
            self.llm = ChatGoogleGenerativeAI(
                model=settings.chat_model,
                google_api_key=settings.google_api_key,
                temperature=0.2,
)
        except Exception as exc:
            logger.error(f"Failed to initialize chat model: {exc}")
            raise RAGChainError(f"Could not initialize the language model: {exc}")

    def _build_messages(self, question: str, history: List[BaseMessage], context: str) -> List[BaseMessage]:
        context_block = (
            f"Context from the knowledge base:\n{context}\n\n"
            f"Question: {question}"
            if context.strip()
            else f"No relevant context was found in the knowledge base.\n\nQuestion: {question}"
        )
        from langchain_core.messages import SystemMessage
        return [SystemMessage(content=SYSTEM_PROMPT), *history, HumanMessage(content=context_block)]

    def ask(self, question: str, session_id: str = None) -> Tuple[str, str, List[Document]]:
        session_id = session_id or str(uuid.uuid4())

        try:
            store = get_vector_store()
            docs = store.similarity_search(question, k=settings.retrieval_k)
        except Exception as exc:
            logger.error(f"Retrieval step failed: {exc}")
            raise RAGChainError(f"Failed to retrieve context: {exc}")

        context = "\n\n---\n\n".join(
            f"[Source: {d.metadata.get('source', 'unknown')}]\n{d.page_content}" for d in docs
        )

        history = session_store.get(session_id)
        messages = self._build_messages(question, history, context)

        try:
            response = self.llm.invoke(messages)
            answer = response.content
        except Exception as exc:
            logger.error(f"LLM generation failed: {exc}")
            raise RAGChainError(f"Failed to generate an answer: {exc}")

        session_store.append(session_id, question, answer)

        return answer, session_id, docs


# Singleton instance
_chatbot: RAGChatbot | None = None


def get_chatbot() -> RAGChatbot:
    global _chatbot
    if _chatbot is None:
        _chatbot = RAGChatbot()
    return _chatbot
