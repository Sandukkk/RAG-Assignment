from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance
from config import settings
from app.core.embeddings import model_embedding

_loc = settings.qdrant_storage_path
qdrant = (
    QdrantClient(url=_loc)
    if _loc.startswith("http://") or _loc.startswith("https://")
    else QdrantClient(path=_loc)
)

VECTOR_SIZE = 384


def ensure_collections():
    existing = {c.name for c in qdrant.get_collections().collections}
    specs = [
        (settings.qdrant_collection,        Distance.COSINE),
        (settings.qdrant_collection_cosine, Distance.COSINE),
        (settings.qdrant_collection_dot,    Distance.DOT),
    ]
    for name, distance in specs:
        if name not in existing:
            qdrant.create_collection(
                collection_name=name,
                vectors_config=VectorParams(size=VECTOR_SIZE, distance=distance),
            )


def search(query: str, k: int = 4) -> list[dict]:
    vector = model_embedding(query).tolist()
    results = qdrant.search(
        collection_name=settings.qdrant_collection,
        query_vector=vector,
        limit=k,
    )
    return [{"text": h.payload.get("text", ""), "score": h.score} for h in results]


def compare_search(query: str, k: int = 4) -> dict:
    vector = model_embedding(query).tolist()
    cosine_hits = qdrant.search(
        collection_name=settings.qdrant_collection_cosine,
        query_vector=vector,
        limit=k,
    )
    dot_hits = qdrant.search(
        collection_name=settings.qdrant_collection_dot,
        query_vector=vector,
        limit=k,
    )
    return {
        "cosine":      [{"text": h.payload.get("text", ""), "score": h.score} for h in cosine_hits],
        "dot_product": [{"text": h.payload.get("text", ""), "score": h.score} for h in dot_hits],
    }
