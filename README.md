# RAG Implementation

Two tasks running as a single FastAPI server on port 8000.

**Task 1** — Upload PDF/TXT → chunk (recursive / semantic / custom) → embed with `all-MiniLM-L6-v2` → store in Qdrant → search with latency metrics → eval with Recall@K and MRR.

**Task 2** — User message → LangGraph ReAct agent (Redis memory) → calls `rag_search` or `book_interview` tool → if booking: validate → save to SQLite → send confirmation email. `/compare` runs the same query on cosine and dot-product collections side-by-side.

---

## Code structure

```
app/
  api/
    ingest.py        /upload_file  /search  /eval
    chat.py          /chat  /book  /compare
  core/
    embeddings.py    SentenceTransformer singleton
    vector_store.py  Qdrant client, search, compare
    database.py      SQLite init + BookingDB
  services/
    chunking.py      recursive / semantic / custom strategies
    extraction.py    PDF and TXT → plain text
    booking.py       validation + SQLite save + SMTP email
    tools.py         LangChain tools (rag_search, book_interview)
    agent.py         LangGraph ReAct graph + Redis checkpointer
main.py              entry point
config.py            pydantic-settings (.env loader)
```

---

## Tech stack

FastAPI · Qdrant (local embedded) · LangGraph · LangChain · OpenAI GPT-4o · SentenceTransformers (`all-MiniLM-L6-v2`) · Redis · SQLite · PyMuPDF · Pydantic-settings · SMTP (Gmail)

---

## Running

Fill in `.env` (OpenAI key, SMTP credentials), then:

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Docs at `http://localhost:8000/docs`. Redis must be running for `/chat`. Only one process at a time can access `./qdrant_storage`.
