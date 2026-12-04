from concurrent.futures import ThreadPoolExecutor
from typing import TypedDict, Annotated
import asyncio
import os

from dotenv import load_dotenv, find_dotenv
from langchain_core.messages import BaseMessage
from langchain_core.tools import StructuredTool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

try:
    from langchain_mcp_adapters.client import MultiServerMCPClient
except ImportError:
    MultiServerMCPClient = None

# Robustly find and load .env from current or parent directories
os.environ["LANGCHAIN_PROJECT"] = "CHAT BOT Langgraph"
load_dotenv(find_dotenv())

# Sync Streamlit Cloud secrets to os.environ (for Groq, LangSmith, and MCP)
try:
    import streamlit as st

    for key in (
        "GROQ_API_KEY",
        "LANGCHAIN_TRACING_V2",
        "LANGCHAIN_ENDPOINT",
        "LANGCHAIN_API_KEY",
        "LANGCHAIN_PROJECT",
        "VERCEL_MCP_URL",
        "VERCEL_MCP_TOKEN",
    ):
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass


# Helper to run async MCP calls safely from synchronous Streamlit code
def _run_async(coro):
    try:
        asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()
    except RuntimeError:
        return asyncio.run(coro)


def _make_sync_tool(async_tool: StructuredTool) -> StructuredTool:
    """Wrap an async-only MCP tool so chatbot.invoke() and chatbot.stream() work synchronously."""
    def _sync_call(**kwargs):
        return _run_async(async_tool.ainvoke(kwargs))

    return StructuredTool(
        name=async_tool.name,
        description=async_tool.description,
        args_schema=async_tool.args_schema,
        func=_sync_call,
        coroutine=async_tool.coroutine,
    )


def load_vercel_mcp_tools() -> list:
    """Fetch tools from the hosted Vercel MCP server."""
    if MultiServerMCPClient is None:
        return []

    mcp_url = os.getenv("VERCEL_MCP_URL", "https://my-remote-mcp.vercel.app/mcp").strip()
    if mcp_url.rstrip("/") == "https://my-remote-mcp.vercel.app":
        mcp_url = "https://my-remote-mcp.vercel.app/mcp"

    server_config = {
        "url": mcp_url,
        "transport": "streamable_http",
    }
    token = os.getenv("VERCEL_MCP_TOKEN", "").strip()
    if token:
        server_config["headers"] = {"Authorization": f"Bearer {token}"}

    try:
        client = MultiServerMCPClient({"vercel_mcp": server_config})
        async_tools = _run_async(client.get_tools())
        return [_make_sync_tool(t) for t in async_tools]
    except Exception:
        # Keep the hosted app running even if the MCP server is temporarily unreachable
        return []


# Initialize Groq LLM and bind remote MCP tools
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.5,
)
tools = load_vercel_mcp_tools()
llm_with_tools = llm.bind_tools(tools) if tools else llm


# Define chat state
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# Define chatbot node
def chat_bot(state: ChatState):
    messages = state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


# Build graph
graph_builder = StateGraph(ChatState)
graph_builder.add_node("chat_bot", chat_bot)
graph_builder.add_edge(START, "chat_bot")

if tools:
    graph_builder.add_node("tools", ToolNode(tools))
    graph_builder.add_conditional_edges("chat_bot", tools_condition)
    graph_builder.add_edge("tools", "chat_bot")
else:
    graph_builder.add_edge("chat_bot", END)

# Add checkpointer and compile
checkpointer = InMemorySaver()
chatbot = graph_builder.compile(checkpointer=checkpointer)
