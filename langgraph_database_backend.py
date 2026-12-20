
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
import sqlite3
import uuid

load_dotenv()

# Initialize LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

# Chat state
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# Chat node
def chat_node(state: ChatState):
    messages = state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


# SQLite connection for LangGraph checkpoints
conn = sqlite3.connect(
    database="chatbot.db",
    check_same_thread=False
)

checkpointer = SqliteSaver(conn=conn)


# Build graph
graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)


# Retrieve all conversation threads
def retrieve_all_threads():
    all_threads = set()

    for checkpoint in checkpointer.list(None):
        all_threads.add(
            checkpoint.config["configurable"]["thread_id"]
        )

    return list(all_threads)


# Generate a meaningful title for a conversation
def generate_chat_title(message):

    prompt = f"""
    Generate a short and meaningful title for this conversation.

    User message: {message}

    Rules:
    - Maximum 6 words
    - Return only the title
    - Do not use quotation marks
    """

    response = llm.invoke(prompt)

    return response.content.strip().strip('"')


# Separate SQLite database for chat titles
title_conn = sqlite3.connect(
    database="chat_titles.db",
    check_same_thread=False
)

title_cursor = title_conn.cursor()

title_cursor.execute("""
    CREATE TABLE IF NOT EXISTS chat_titles (
        thread_id TEXT PRIMARY KEY,
        title TEXT
    )
""")

title_conn.commit()


# Save chat title
def save_chat_title(thread_id, title):

    title_cursor.execute("""
        INSERT OR REPLACE INTO chat_titles (thread_id, title)
        VALUES (?, ?)
    """, (str(thread_id), title))

    title_conn.commit()


# Retrieve all chat titles
def retrieve_chat_titles():

    title_cursor.execute("""
        SELECT thread_id, title FROM chat_titles
    """)

    return title_cursor.fetchall()


# Get title of a particular thread
def get_chat_title(thread_id):

    title_cursor.execute("""
        SELECT title FROM chat_titles
        WHERE thread_id = ?
    """, (str(thread_id),))

    result = title_cursor.fetchone()

    return result[0] if result else None

from langchain_core.messages import HumanMessage


def ensure_chat_title(thread_id):

    # Check whether title already exists
    existing_title = get_chat_title(thread_id)

    if existing_title:
        return existing_title

    # Retrieve conversation from LangGraph
    config = {
        "configurable": {
            "thread_id": str(thread_id)
        }
    }

    state = chatbot.get_state(config)

    messages = state.values.get("messages", [])

    # Generate title from first user message
    for message in messages:

        if isinstance(message, HumanMessage):

            title = generate_chat_title(message.content)

            save_chat_title(thread_id, title)

            return title

    return str(thread_id)