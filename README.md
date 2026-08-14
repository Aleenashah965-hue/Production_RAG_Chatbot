# 🤖 Production RAG Chatbot

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge\&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green?style=for-the-badge\&logo=fastapi)
![LangChain](https://img.shields.io/badge/LangChain-RAG-blueviolet?style=for-the-badge)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20DB-purple?style=for-the-badge)
![OpenAI](https://img.shields.io/badge/OpenAI-LLM-black?style=for-the-badge\&logo=openai)
![Docker](https://img.shields.io/badge/Docker-Ready-blue?style=for-the-badge\&logo=docker)

### **AlgoHub Generative AI Internship – Week 7 Project**

A production-style **Retrieval-Augmented Generation (RAG) chatbot** built with **FastAPI, LangChain, ChromaDB, and OpenAI**.

</div>

---

## 📖 Overview

A document-based AI chatbot that allows users to upload **PDF, DOCX, TXT, and Markdown files**, build a searchable knowledge base, and ask questions grounded in their documents.

### ✨ Features

* 📄 Multi-format document ingestion
* 🔍 Semantic search with ChromaDB
* 💬 Conversational session memory
* 📚 Source citations
* 🔐 API key authentication
* 🧾 Structured logging & error handling
* 🗂️ Document management
* 🩺 Health check endpoint
* 🧪 Pytest test suite
* 🐳 Docker-ready deployment

---

## 🧠 RAG Workflow

```text
Document Upload
      ↓
Chunk & Embed
      ↓
ChromaDB
      ↓
User Question
      ↓
Semantic Retrieval
      ↓
OpenAI + Context
      ↓
Answer + Sources
```

---

## 🛠️ Tech Stack

* Python 3.11
* FastAPI
* LangChain
* OpenAI
* ChromaDB
* Pydantic
* Pytest
* Docker

---

## 📂 Project Structure

```text
Production_RAG_Chatbot/
│
├── app/
│   ├── main.py
│   ├── config.py
│   ├── auth.py
│   ├── models.py
│   ├── document_processor.py
│   ├── vector_store.py
│   └── rag_chain.py
│
├── tests/
├── .env.example
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## 🚀 Installation

```bash
git clone https://github.com/Aleenashah965-hue/Production_RAG_Chatbot.git
cd Production_RAG_Chatbot

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
```

Create `.env`:

```env
API_KEY=your-secret-key
OPENAI_API_KEY=your-openai-api-key
```

Run:

```bash
uvicorn app.main:app --reload
```

API Docs:

```text
http://localhost:8000/docs
```

Run tests:

```bash
pytest -v
```

---

## 🎯 Skills Demonstrated

**RAG • LangChain • OpenAI • ChromaDB • FastAPI • REST APIs • Semantic Search • Authentication • Testing • Docker • Git & GitHub**

---

## 🎓 Internship Project

Developed as part of the **AlgoHub Generative AI Internship – Week 7**, focusing on building a **production-oriented RAG AI service**.

---

## 👩‍💻 Developed By

**Aleena Shah**
🎓 BS Computer Science | UET Mardan
💼 AlgoHub Generative AI Intern

**GitHub:** https://github.com/Aleenashah965-hue

---

<div align="center">

⭐ **If you like this project, consider starring the repository!**

Made with 💙 by **Aleena Shah**

</div>
