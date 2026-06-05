import uvicorn
from fastapi import FastAPI

from app.core.database import init_db
from app.core.vector_store import ensure_collections
from app.services.agent import init_agent
from app.api.ingest import router as ingest_router
from app.api.chat import router as chat_router

app = FastAPI(
    title="RAG Implementation — Tasks 1 & 2",
    description=(
        "**Task 1** — Document ingestion: upload PDF/TXT, chunk (recursive / semantic / custom), "
        "embed with all-MiniLM-L6-v2, store in Qdrant. Endpoints: /upload_file, /search, /eval.\n\n"
        "**Task 2** — LangGraph ReAct agent with Redis memory, interview booking with email, "
        "and similarity-search comparison (cosine vs dot-product). "
        "Endpoints: /chat, /book, /compare."
    ),
    version="1.0.0",
)

app.include_router(ingest_router)
app.include_router(chat_router)


@app.on_event("startup")
def startup():
    init_db()
    ensure_collections()
    try:
        init_agent()
    except Exception as exc:
        print(f"[Warning] Redis unavailable — /chat endpoint disabled: {exc}")


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
