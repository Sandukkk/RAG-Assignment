import uuid
import os
import tempfile
import sqlite3
import time
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, UploadFile, File, Query
from pydantic import BaseModel
from qdrant_client.models import PointStruct

from config import settings
from app.core.embeddings import model_embedding
from app.core.vector_store import qdrant, VECTOR_SIZE
from app.services.chunking import recursive_chunking, semantic_chunking, custom_chunking
from app.services.extraction import extract_file

router = APIRouter(tags=["Task 1 — Document Ingestion & Search"])

EMBEDDING_MODEL_NAME = "all-minilm-l6-v2"

_CHUNKING_METHODS = {
    "recursive": ("recursive(chunk_size=512, chunk_overlap=100)", recursive_chunking),
    "semantic":  ("semantic(similarity_threshold=0.5)",            semantic_chunking),
    "custom":    ("custom(paragraph_aware, max_chars=600)",        custom_chunking),
}


@router.post("/upload_file")
async def upload_file(
    file: UploadFile = File(...),
    chunking_method: str = Query(
        "recursive",
        description="Chunking strategy to use",
        enum=["recursive", "semantic", "custom"],
    ),
):
    filename = file.filename
    ext = os.path.splitext(filename)[1].lower()
    if ext not in (".txt", ".pdf"):
        raise HTTPException(400, "Only .txt and .pdf files are supported.")

    try:
        contents = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name
    finally:
        await file.close()

    try:
        text = extract_file(tmp_path)
        if not text or not text.strip():
            raise HTTPException(422, "No text could be extracted from the file.")

        method_label, chunk_fn = _CHUNKING_METHODS[chunking_method]

        t0 = time.perf_counter()
        chunks = chunk_fn(text)
        chunk_time_ms = (time.perf_counter() - t0) * 1000

        if not chunks:
            raise HTTPException(422, "Chunking produced no chunks.")

        doc_id = str(uuid.uuid4())
        points: list[PointStruct] = []
        chunk_rows: list[tuple] = []

        for i, chunk in enumerate(chunks):
            vector = model_embedding(chunk).tolist()
            chunk_id = str(uuid.uuid4())
            payload = {
                "text": chunk,
                "document_id": doc_id,
                "file_name": filename,
                "position": i,
            }
            points.append(PointStruct(id=chunk_id, vector=vector, payload=payload))
            chunk_rows.append((chunk_id, doc_id, i, len(chunk)))

        # Store in all three collections so /compare has data
        for collection in (
            settings.qdrant_collection,
            settings.qdrant_collection_cosine,
            settings.qdrant_collection_dot,
        ):
            qdrant.upsert(collection_name=collection, points=points)

        with sqlite3.connect(settings.metadata_db_path) as conn:
            conn.execute(
                """INSERT INTO documents
                   (id, file_name, file_type, chunking_method, embedding_model,
                    vector_dim, chunk_count, uploaded_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    doc_id, filename, ext, method_label, EMBEDDING_MODEL_NAME,
                    VECTOR_SIZE, len(chunks), datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.executemany(
                "INSERT INTO chunks (id, document_id, position, char_len) VALUES (?, ?, ?, ?)",
                chunk_rows,
            )

    finally:
        os.remove(tmp_path)

    return {
        "document_id": doc_id,
        "filename": filename,
        "chunks_stored": len(points),
        "chunking_method": method_label,
        "chunk_time_ms": round(chunk_time_ms, 2),
        "embedding_model": EMBEDDING_MODEL_NAME,
        "status": "success",
    }


@router.get("/search")
async def search_endpoint(q: str = Query(..., min_length=1), top_k: int = 5):
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    query_vec = model_embedding(q).tolist()
    timings["embed_ms"] = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    hits = qdrant.search(
        collection_name=settings.qdrant_collection,
        query_vector=query_vec,
        limit=top_k,
    )
    timings["search_ms"] = (time.perf_counter() - t0) * 1000
    timings["total_ms"] = timings["embed_ms"] + timings["search_ms"]

    return {
        "query": q,
        "results": [
            {
                "id": str(h.id),
                "score": h.score,
                "text": h.payload.get("text"),
                "file_name": h.payload.get("file_name"),
                "position": h.payload.get("position"),
            }
            for h in hits
        ],
        "latency_ms": {k: round(v, 2) for k, v in timings.items()},
    }


def _recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    return 1.0 if any(r in relevant for r in retrieved[:k]) else 0.0


def _reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for i, r in enumerate(retrieved, start=1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    if not n:
        return 0.0
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


class EvalQuery(BaseModel):
    question: str
    relevant_chunk_ids: list[str]


def run_eval(eval_set: list[EvalQuery], top_k: int = 5) -> dict:
    if eval_set:
        model_embedding(eval_set[0].question)  # warmup

    recalls, rrs, embed_times, search_times = [], [], [], []

    for item in eval_set:
        t0 = time.perf_counter()
        qvec = model_embedding(item.question).tolist()
        embed_times.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        hits = qdrant.search(
            collection_name=settings.qdrant_collection,
            query_vector=qvec,
            limit=top_k,
        )
        search_times.append((time.perf_counter() - t0) * 1000)

        ids = [str(h.id) for h in hits]
        relevant = set(item.relevant_chunk_ids)
        recalls.append(_recall_at_k(ids, relevant, top_k))
        rrs.append(_reciprocal_rank(ids, relevant))

    return {
        "n_queries": len(eval_set),
        "top_k": top_k,
        f"recall@{top_k}": sum(recalls) / len(recalls) if recalls else 0.0,
        "mrr": sum(rrs) / len(rrs) if rrs else 0.0,
        "embed_ms_median": round(_median(embed_times), 2),
        "search_ms_median": round(_median(search_times), 2),
        "total_ms_median": round(_median(embed_times) + _median(search_times), 2),
    }


@router.post("/eval")
async def eval_endpoint(eval_set: list[EvalQuery], top_k: int = 5):
    return run_eval(eval_set, top_k=top_k)
