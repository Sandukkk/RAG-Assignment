import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.core.embeddings import model_embedding


def recursive_chunking(text: str) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=512, chunk_overlap=100, separators=["\n\n", "\n", ". ", " ", ""]
    )
    return splitter.split_text(text)


def semantic_chunking(text: str, similarity_threshold: float = 0.5) -> list[str]:
    sentences = [s.strip() for s in text.split(".") if s.strip()]
    if not sentences:
        return [text]

    embeddings = model_embedding(sentences)
    chunks: list[str] = []
    current: list[str] = [sentences[0]]

    for i in range(1, len(sentences)):
        similarity = np.dot(embeddings[i - 1], embeddings[i]) / (
            np.linalg.norm(embeddings[i - 1]) * np.linalg.norm(embeddings[i]) + 1e-9
        )
        if similarity < similarity_threshold:
            chunks.append(". ".join(current))
            current = [sentences[i]]
        else:
            current.append(sentences[i])

    if current:
        chunks.append(". ".join(current))

    return chunks


def custom_chunking(text: str, max_chars: int = 600) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return [text] if text.strip() else []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for para in paragraphs:
        if current_len + len(para) > max_chars and current:
            chunks.append("\n\n".join(current))
            current = [para]
            current_len = len(para)
        else:
            current.append(para)
            current_len += len(para)

    if current:
        chunks.append("\n\n".join(current))

    return chunks
