# Company Policy Assistant - Submission

## Candidate
AI Engineering Intern Applicant

---

## Project Overview

This project is a **Retrieval-Augmented Generation (RAG) Company Policy Assistant**.

It answers user questions strictly based on internal company policy documents.

If the answer is not found in the documents, the system responds with:
"I don't know"

---

## Architecture

The system consists of:

### 1. Data Ingestion
- Policy documents (PDF, TXT, MD) are loaded
- Text is chunked
- Embeddings are generated using `sentence-transformers`
- Stored in a ChromaDB vector database

### 2. Retrieval (RAG)
- User question is converted into embeddings
- Top-k relevant chunks are retrieved from vector DB

### 3. LLM Generation
- Retrieved context is passed to FLAN-T5 model
- Model generates a final answer strictly from context

### 4. API Layer
- Built with FastAPI
- Endpoint: `/query`

### 5. UI Layer
- Built using Streamlit
- Simple interface for asking questions

---

##  How to Run the Project

### 1. Install dependencies
```bash
pip install -r requirements.txt