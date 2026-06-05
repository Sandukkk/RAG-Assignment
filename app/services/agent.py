from typing import Annotated, Sequence, TypedDict

from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.redis import RedisSaver

from config import settings
from app.services.tools import ALL_TOOLS


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


_llm = ChatOpenAI(
    model="gpt-4o",
    temperature=0,
    openai_api_key=settings.openai_api_key,
).bind_tools(ALL_TOOLS)


def _reason(state: AgentState) -> dict:
    return {"messages": [_llm.invoke(state["messages"])]}


def _should_use_tool(state: AgentState) -> str:
    last = state["messages"][-1]
    return "tools" if (hasattr(last, "tool_calls") and last.tool_calls) else "end"


def _build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("reason", _reason)
    graph.add_node("tools", ToolNode(ALL_TOOLS))
    graph.set_entry_point("reason")
    graph.add_conditional_edges("reason", _should_use_tool, {"tools": "tools", "end": END})
    graph.add_edge("tools", "reason")
    return graph


# Build graph without checkpointer at import time; checkpointer attached at startup
_graph_builder = _build_graph()

# Set by init_agent() during app startup
agent = None


def init_agent():
    global agent
    checkpointer = RedisSaver.from_conn_string(settings.redis_url)
    checkpointer.setup()
    agent = _graph_builder.compile(checkpointer=checkpointer)
