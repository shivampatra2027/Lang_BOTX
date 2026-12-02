import streamlit as st
import uuid
from langchain_core.messages import AIMessageChunk, HumanMessage
from langgraph_tool_backend import chatbot

# ********************************** Page Setup **********************************
st.set_page_config(
    page_title="LangGraph Chatbot",
    page_icon="🤖",
    layout="centered"
)

# ********************************** Session Setup **********************************
if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = {}

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = str(uuid.uuid4())
    st.session_state["chat_threads"][st.session_state["thread_id"]] = []

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

# Synchronize message history with the active thread
st.session_state["message_history"] = st.session_state["chat_threads"].get(
    st.session_state["thread_id"], []
)

# ********************************** Sidebar UI **********************************
st.sidebar.title("LangGraph Chatbot")

# "New Chat" button creates a fresh thread
if st.sidebar.button("➕ New Chat", use_container_width=True):
    new_thread_id = str(uuid.uuid4())
    st.session_state["thread_id"] = new_thread_id
    st.session_state["chat_threads"][new_thread_id] = []
    st.session_state["message_history"] = []
    st.rerun()

st.sidebar.divider()
st.sidebar.subheader("Past Conversations")

# Radio selector to switch between conversation threads
thread_ids = list(st.session_state["chat_threads"].keys())
if thread_ids: 
    def format_thread_label(t_id):
        history = st.session_state["chat_threads"].get(t_id, [])
        if history and len(history) > 0:
            first_msg = history[0]["content"]
            preview = first_msg[:24] + "..." if len(first_msg) > 24 else first_msg
            return f"💬 {preview}"
        return f"💬 Chat ({t_id[:8]})"

    current_index = thread_ids.index(st.session_state["thread_id"]) if st.session_state["thread_id"] in thread_ids else 0
    selected_thread = st.sidebar.radio(
        "Select Thread",
        options=thread_ids,
        format_func=format_thread_label,
        index=current_index,
        label_visibility="collapsed"
    )

    if selected_thread != st.session_state["thread_id"]:
        st.session_state["thread_id"] = selected_thread
        st.session_state["message_history"] = st.session_state["chat_threads"][selected_thread]
        st.rerun()

# ********************************** Main Chat UI **********************************
st.title("AI Chatbot")
st.caption(f"Thread ID: `{st.session_state['thread_id'][:8]}...` | Powered by LangGraph & Groq")

# Display previous messages for the active thread
for message in st.session_state["message_history"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ********************************** Chat Input & Streaming **********************************
user_input = st.chat_input("Type your message here...")

if user_input:
    # 1. Display and save user message
    with st.chat_message("user"):
        st.markdown(user_input)

    st.session_state["message_history"].append({
        "role": "user",
        "content": user_input
    })
    st.session_state["chat_threads"][st.session_state["thread_id"]] = st.session_state["message_history"]

    # 2. Stream assistant response from LangGraph
    with st.chat_message("assistant"):
        config = {  
            "configurable": {
                "thread_id": st.session_state["thread_id"]
            }
        }
        def response_generator():
            try:
                for message_chunk, metadata in chatbot.stream(
                    {"messages": [HumanMessage(content=user_input)]},
                    config=config,
                    stream_mode="messages"
                ):
                    if isinstance(message_chunk, AIMessageChunk) and message_chunk.content:
                        yield message_chunk.content
            except Exception as e:
                yield f"\n\n*Error: {e}*"

        ai_response = st.write_stream(response_generator())

        # Save assistant message
        st.session_state["message_history"].append({
            "role": "assistant",
            "content": ai_response
        })
        st.session_state["chat_threads"][st.session_state["thread_id"]] = st.session_state["message_history"]
