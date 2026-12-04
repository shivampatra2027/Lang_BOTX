# backend.py

from typing import TypedDict, Annotated
import os
import requests

from dotenv import load_dotenv, find_dotenv
from langchain_core.messages import BaseMessage
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

# Optional: Needed only when connecting to a remote/local MCP server
# Install with: pip install langchain-mcp-adapters
try:
    from langchain_mcp_adapters.client import MultiServerMCPClient
except ImportError:
    MultiServerMCPClient = None

# Set LangSmith project name and load .env variables
os.environ["LANGCHAIN_PROJECT"] = "LANGGRAPH TOOL PROJECT"
load_dotenv(find_dotenv())

# -------------------
# 1. LLM Setup
# -------------------
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.5,
)

# -------------------
# 2. Local Tools
# -------------------
# Web search tool using DuckDuckGo
search_tool = DuckDuckGoSearchRun(region="us-en")


@tool
def calculator(first_num: float, second_num: float, operation: str) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div
    """
    try:
        if operation == "add":
            result = first_num + second_num
        elif operation == "sub":
            result = first_num - second_num
        elif operation == "mul":
            result = first_num * second_num
        elif operation == "div":
            if second_num == 0:
                return {"error": "Division by zero is not allowed"}
            result = first_num / second_num
        else:
            return {"error": f"Unsupported operation '{operation}'"}

        return {
            "first_num": first_num,
            "second_num": second_num,
            "operation": operation,
            "result": result,
        }
    except Exception as e:
        return {"error": str(e)}


@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch latest stock price for a given symbol (e.g. 'AAPL', 'TSLA')
    using Alpha Vantage.
    """
    url = f"https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=C9PE94QUEW9VWGFM"
    r = requests.get(url)
    return r.json()


local_tools = [search_tool, get_stock_price, calculator]

# -------------------
# 3. Remote Vercel MCP Configuration
# -------------------
# Paste your deployed Vercel MCP endpoint URL here (or set VERCEL_MCP_URL in .env)
# Note: Depending on your Vercel route, the path is usually /api/mcp, /mcp, or /sse
VERCEL_MCP_URL = os.getenv("VERCEL_MCP_URL", "https://my-remote-mcp.vercel.app/mcp")
VERCEL_MCP_TOKEN = os.getenv("VERCEL_MCP_TOKEN", "")  # Optional bearer token if protected


async def load_mcp_tools() -> list:
    """Connect to the remote Vercel MCP server and fetch its tools."""
    if not VERCEL_MCP_URL or MultiServerMCPClient is None:
        return []

    mcp_url = VERCEL_MCP_URL.strip()
    if mcp_url.rstrip("/") == "https://my-remote-mcp.vercel.app":
        mcp_url = "https://my-remote-mcp.vercel.app/mcp"

    server_config = {
        "url": mcp_url,
        # Use "streamable_http" for /mcp endpoints, or "sse" for legacy /sse endpoints
        "transport": "streamable_http",
    }

    # Include Authorization header only if a token is provided
    if VERCEL_MCP_TOKEN:
        server_config["headers"] = {"Authorization": f"Bearer {VERCEL_MCP_TOKEN}"}

    try:
        client = MultiServerMCPClient({"vercel_mcp": server_config})
        return await client.get_tools()
    except Exception:
        return []


# -------------------
# 4. State & Checkpointer
# -------------------
class ChatState(TypedDict):
    # add_messages appends new messages instead of overwriting history
    messages: Annotated[list[BaseMessage], add_messages]


# In-memory checkpointer (stores conversation state per thread_id)
checkpointer = InMemorySaver()


# -------------------
# 5. Graph Builders
# -------------------
async def build_async_chatbot():
    """
    Build an async LangGraph chatbot with both local tools and remote Vercel MCP tools.
    Use this with `await chatbot.ainvoke(...)` or `async for ... in chatbot.astream(...)`.
    """
    mcp_tools = await load_mcp_tools()
    all_tools = [*local_tools, *mcp_tools]
    llm_with_tools = llm.bind_tools(all_tools)

    async def chat_node(state: ChatState):
        """LLM node that either answers directly or requests a tool call."""
        response = await llm_with_tools.ainvoke(state["messages"])
        return {"messages": [response]}

    tool_node = ToolNode(all_tools)

    graph = StateGraph(ChatState)
    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", tool_node)

    # Start -> LLM -> (if tool call) -> Tools -> back to LLM -> End
    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")

    return graph.compile(checkpointer=checkpointer)


# Default synchronous graph (uses local_tools only, no MCP)
llm_with_local_tools = llm.bind_tools(local_tools)


def chat_node(state: ChatState):
    """Synchronous LLM node for local tools."""
    response = llm_with_local_tools.invoke(state["messages"])
    return {"messages": [response]}


sync_graph = StateGraph(ChatState)
sync_graph.add_node("chat_node", chat_node)
sync_graph.add_node("tools", ToolNode(local_tools))
sync_graph.add_edge(START, "chat_node")
sync_graph.add_conditional_edges("chat_node", tools_condition)
sync_graph.add_edge("tools", "chat_node")

chatbot = sync_graph.compile(checkpointer=checkpointer)


# -------------------
# 6. Helper
# -------------------
def retrieve_all_threads():
    """Return all unique thread_ids stored in the checkpointer."""
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])
    return list(all_threads)
