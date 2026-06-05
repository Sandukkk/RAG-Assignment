import json

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from config import settings
from app.core.vector_store import search
from app.services.booking import process_booking

_llm = ChatOpenAI(model="gpt-4o", temperature=0, openai_api_key=settings.openai_api_key)


@tool(description="Search the knowledge base to answer a factual question. Use this when the user asks anything about the uploaded documents.")
def rag_search(query: str) -> str:
    docs = search(query, k=4)
    if not docs:
        return "I could not find any relevant information in the knowledge base."

    context = "\n\n".join(f"Chunk {i + 1}: {d['text']}" for i, d in enumerate(docs))
    prompt = (
        "Answer the question using only the context below.\n"
        "If the answer is not in the context, say 'I don't know'.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}"
    )
    return _llm.invoke(prompt).content


@tool(description="Book an interview slot. Input must be a JSON string with keys: full_name, email, date (YYYY-MM-DD), time (HH:MM). Example: '{\"full_name\": \"Jane Doe\", \"email\": \"jane@example.com\", \"date\": \"2025-10-20\", \"time\": \"14:00\"}'")
def book_interview(booking_json: str) -> str:
    try:
        data = json.loads(booking_json)
    except json.JSONDecodeError:
        return "Invalid input — provide a valid JSON string."

    try:
        result = process_booking(
            full_name=data.get("full_name", ""),
            email=data.get("email", ""),
            date=data.get("date", ""),
            time=data.get("time", ""),
        )
        return result["message"]
    except ValueError as exc:
        return f"Booking failed: {exc}"


ALL_TOOLS = [rag_search, book_interview]
