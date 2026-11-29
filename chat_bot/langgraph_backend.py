from typing import TypedDict, Annotated
import os

from dotenv import load_dotenv, find_dotenv
from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver

# Robustly find and load .env from current or parent directories
os.environ['LANGCHAIN_PROJECT']='CHAT BOT Langgraph'
load_dotenv(find_dotenv())


# Sync Streamlit Cloud secrets to os.environ (for Groq & LangSmith)
try:
    import streamlit as st
    for key in (
        "GROQ_API_KEY",
        "LANGCHAIN_TRACING_V2",
        "LANGCHAIN_ENDPOINT",
        "LANGCHAIN_API_KEY",
        "LANGCHAIN_PROJECT",
    ):
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = str(st.secrets[key])
except Exception:
    pass

# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.5
)

# Define chat state
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

# Define chatbot node
def chat_bot(state: ChatState):
    messages = state["messages"]
    response = llm.invoke(messages)
    return {
        "messages": [response]
    }

# Build graph
graph_builder = StateGraph(ChatState)
graph_builder.add_node("chat_bot", chat_bot)
graph_builder.add_edge(START, "chat_bot")
graph_builder.add_edge("chat_bot", END)

# Add checkpointer and compile
checkpointer = InMemorySaver()
chatbot = graph_builder.compile(checkpointer=checkpointer)
