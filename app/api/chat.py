from fastapi import APIRouter, HTTPException
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

import app.services.agent as _agent_module
from app.core.vector_store import compare_search
from app.services.booking import process_booking

router = APIRouter(tags=["Task 2 — Agent, Booking & Search Comparison"])


class ChatRequest(BaseModel):
    session_id: str
    message: str


class BookingRequest(BaseModel):
    full_name: str
    email: str
    date: str
    time: str


@router.post("/chat")
def chat(request: ChatRequest):
    if _agent_module.agent is None:
        raise HTTPException(status_code=503, detail="Agent not initialised — is Redis running?")
    try:
        result = _agent_module.agent.invoke(
            {"messages": [HumanMessage(content=request.message)]},
            config={"configurable": {"thread_id": request.session_id}},
        )
        reply = result["messages"][-1].content
        return {"session_id": request.session_id, "reply": reply}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/book")
def book(request: BookingRequest):
    try:
        return process_booking(
            full_name=request.full_name,
            email=request.email,
            date=request.date,
            time=request.time,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/compare")
def compare(query: str, k: int = 4):
    try:
        results = compare_search(query=query, k=k)
        return {"query": query, "results": results}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
