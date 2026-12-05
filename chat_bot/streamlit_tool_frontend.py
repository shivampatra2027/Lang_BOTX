import asyncio
import uuid
import streamlit as st
from langchain_core.messages import HumanMessage, AIMessageChunk
from langgraph_tool_backend import (
    build_async_chatbot,
    get_thread_pdf_info,
    ingest_pdf,
)

# ********************************** Page Setup **********************************
st.set_page_config(
    page_title="LangGraph Tool & MCP Chatbot",
    page_icon="🛠️",
    layout="centered"
)


# Cache the async chatbot so we don't re-fetch MCP tools on every Streamlit rerun
@st.cache_resource
def get_chatbot():
    return asyncio.run(build_async_chatbot())


chatbot = get_chatbot()

# ********************************** Session Setup **********************************
if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = {}

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = str(uuid.uuid4())
    st.session_state["chat_threads"][st.session_state["thread_id"]] = []

st.session_state["message_history"] = st.session_state["chat_threads"].get(
    st.session_state["thread_id"], []
)

# ********************************** Sidebar UI **********************************
st.sidebar.title("LangGraph MCP Chatbot")

if st.sidebar.button("➕ New Chat", use_container_width=True):
    new_thread_id = str(uuid.uuid4())
    st.session_state["thread_id"] = new_thread_id
    st.session_state["chat_threads"][new_thread_id] = []
    st.session_state["message_history"] = []
    st.rerun()

st.sidebar.divider()
st.sidebar.subheader("📄 Document RAG")

# Show currently indexed PDF for this thread (if any)
active_pdf = get_thread_pdf_info(st.session_state["thread_id"])
if active_pdf:
    st.sidebar.success(
        f"Indexed: `{active_pdf['filename']}` ({active_pdf['chunks']} chunks)"
    )
else:
    st.sidebar.info("No PDF uploaded for this chat yet.")

uploaded_pdf = st.sidebar.file_uploader(
    "Upload a PDF",
    type=["pdf"],
    key=f"pdf_{st.session_state['thread_id']}",
)

if uploaded_pdf is not None:
    already_loaded = (
        active_pdf is not None and active_pdf.get("filename") == uploaded_pdf.name
    )
    if not already_loaded:
        with st.sidebar.status("Indexing PDF for RAG...", expanded=False) as status:
            try:
                summary = ingest_pdf(
                    uploaded_pdf.getvalue(),
                    uploaded_pdf.name,
                    st.session_state["thread_id"],
                )
                status.update(
                    label=f"Ready: {summary['filename']} ({summary['chunks']} chunks)",
                    state="complete",
                )
                st.rerun()
            except Exception as e:
                status.update(label=f"PDF indexing failed: {e}", state="error")

st.sidebar.divider()
st.sidebar.subheader("Past Conversations")

thread_ids = list(st.session_state["chat_threads"].keys())
if thread_ids:
    def format_thread_label(t_id):
        history = st.session_state["chat_threads"].get(t_id, [])
        if history:
            first_msg = history[0]["content"]
            preview = first_msg[:24] + "..." if len(first_msg) > 24 else first_msg
            return f"💬 {preview}"
        return f"💬 Chat ({t_id[:8]})"

    current_index = (
        thread_ids.index(st.session_state["thread_id"])
        if st.session_state["thread_id"] in thread_ids
        else 0
    )
    selected_thread = st.sidebar.radio(
        "Select Thread",
        options=thread_ids,
        format_func=format_thread_label,
        index=current_index,
        label_visibility="collapsed",
    )

    if selected_thread != st.session_state["thread_id"]:
        st.session_state["thread_id"] = selected_thread
        st.session_state["message_history"] = st.session_state["chat_threads"][selected_thread]
        st.rerun()

# ********************************** Main Chat UI **********************************
st.title("AI Tool & MCP Chatbot")
st.caption(f"Thread ID: `{st.session_state['thread_id'][:8]}...` | Tools + Vercel MCP")

for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ********************************** Chat Input & Async Streaming **********************************
user_input = st.chat_input("Ask anything (search, math, stock price, or MCP tools)...")


async def run_chat_turn(prompt: str, config: dict) -> str:
    """Invoke the async LangGraph + MCP workflow and collect AI text chunks."""
    chunks = []
    async for msg_chunk, _metadata in chatbot.astream(
        {"messages": [HumanMessage(content=prompt)]},
        config=config,
        stream_mode="messages",
    ):
        # Only collect AI text; skip raw ToolMessage JSON payloads
        if isinstance(msg_chunk, AIMessageChunk) and msg_chunk.content:
            chunks.append(msg_chunk.content)
    return "".join(chunks)


if user_input:
    # 1. Display and save user message
    with st.chat_message("user"):
        st.markdown(user_input)

    st.session_state["message_history"].append({"role": "user", "content": user_input})
    st.session_state["chat_threads"][st.session_state["thread_id"]] = st.session_state["message_history"]

    # 2. Run async backend and display response
    with st.chat_message("assistant"):
        config = {"configurable": {"thread_id": st.session_state["thread_id"]}}
        with st.spinner("Thinking & checking tools..."):
            try:
                ai_response = asyncio.run(run_chat_turn(user_input, config))
            except Exception as e:
                ai_response = f"*Error: {e}*"
        st.markdown(ai_response)

    st.session_state["message_history"].append({"role": "assistant", "content": ai_response})
    st.session_state["chat_threads"][st.session_state["thread_id"]] = st.session_state["message_history"]
