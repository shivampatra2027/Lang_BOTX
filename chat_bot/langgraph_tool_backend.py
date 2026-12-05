# backend.py

from typing import TypedDict, Annotated
import os
import sys
import tempfile
import requests

from dotenv import load_dotenv, find_dotenv
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
import chromadb
from langchain_chroma import Chroma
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


# -------------------
# 2B. RAG (PDF Upload -> Chroma Cloud -> Retriever Tool)
# -------------------
_THREAD_RETRIEVERS: dict = {}
_THREAD_METADATA: dict = {}


def _get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=os.getenv("GEMINI_API_KEY"),
    )


def _get_chroma_vector_store() -> Chroma:
    """Connect to Chroma Cloud using credentials from .env."""
    chroma_client = chromadb.CloudClient(
        api_key=os.getenv("CHROMA_API_KEY"),
        tenant=os.getenv("CHROMA_TENANT"),
        database=os.getenv("CHROMA_DATABASE"),
    )
    return Chroma(
        client=chroma_client,
        collection_name="langgraph_rag",
        embedding_function=_get_embeddings(),
    )

def ingest_pdf(file_bytes: bytes, filename: str, thread_id: str) -> dict:
    """Parse, chunk, and store an uploaded PDF into Chroma Cloud for a specific chat thread."""
    if not file_bytes:
        raise ValueError("Uploaded PDF is empty.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(file_bytes)
        tmp_path = tmp_file.name

    try:
        docs = PyPDFLoader(tmp_path).load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(docs)

        # Tag each chunk with thread_id and filename so threads stay isolated in Chroma Cloud
        for chunk in chunks:
            chunk.metadata["thread_id"] = str(thread_id)
            chunk.metadata["filename"] = filename

        vector_store = _get_chroma_vector_store()
        vector_store.add_documents(chunks)

        _THREAD_RETRIEVERS[str(thread_id)] = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4, "filter": {"thread_id": str(thread_id)}},
        )
        summary = {"filename": filename, "pages": len(docs), "chunks": len(chunks)}
        _THREAD_METADATA[str(thread_id)] = summary
        return summary
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def get_thread_pdf_info(thread_id: str) -> dict | None:
    """Return metadata for the PDF currently indexed in this thread, if any."""
    return _THREAD_METADATA.get(str(thread_id))


@tool
def rag_tool(query: str, config: RunnableConfig) -> dict:
    """
    Search the PDF uploaded in the current chat thread from Chroma Cloud.
    Use this whenever the user asks about their uploaded document or PDF.
    """
    thread_id = config.get("configurable", {}).get("thread_id")
    retriever = _THREAD_RETRIEVERS.get(str(thread_id))
    if retriever is None:
        return {"error": "No PDF has been uploaded for this chat thread yet."}

    docs = retriever.invoke(query)
    return {
        "query": query,
        "filename": _THREAD_METADATA.get(str(thread_id), {}).get("filename"),
        "context": [doc.page_content for doc in docs],
    }

local_tools = [search_tool, get_stock_price, calculator, rag_tool]

# -------------------
# 3. Remote Vercel MCP Configuration
# -------------------
# Paste your deployed Vercel MCP endpoint URL here (or set VERCEL_MCP_URL in .env)
# Note: Depending on your Vercel route, the path is usually /api/mcp, /mcp, or /sse
VERCEL_MCP_URL = os.getenv("VERCEL_MCP_URL", "https://my-remote-mcp.vercel.app/mcp")
VERCEL_MCP_TOKEN = os.getenv("VERCEL_MCP_TOKEN", "")  # Optional bearer token if protected



async def load_mcp_tools() -> list:
    """Connect to both remote Vercel MCP and local stdio MCP servers."""
    if MultiServerMCPClient is None:
        return []

    servers = {}

    # 1. Remote Vercel MCP server
    if VERCEL_MCP_URL:
        vercel_config = {
            "url": VERCEL_MCP_URL,
            "transport": "streamable_http",
        }
        if VERCEL_MCP_TOKEN:
            vercel_config["headers"] = {"Authorization": f"Bearer {VERCEL_MCP_TOKEN}"}
        servers["vercel_mcp"] = vercel_config

    # 2. Local Python MCP server (stdio) - uncomment and set a real file path to enable
    # servers["local_mcp"] = {
    #     "command": sys.executable,  # Uses your active myenv Python
    #     "args": ["path/to/your_local_mcp_server.py"],
    #     "transport": "stdio",
    # }

    # (Optional) Local Node/npx MCP server example:
    # servers["filesystem"] = {
    #     "command": "npx",
    #     "args": ["-y", "@modelcontextprotocol/server-filesystem", "F:/ML_Stuffing/Langgraph"],
    #     "transport": "stdio",
    # }

    client = MultiServerMCPClient(servers)
    return await client.get_tools()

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