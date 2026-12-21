
from langgraph.graph import StateGraph, START
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from dotenv import load_dotenv
import sqlite3
import requests
import os

load_dotenv()

# -------------------
# 1. Initialize LLM
# -------------------

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

# -------------------
# 2. Tools
# -------------------

# DuckDuckGo Search
search_tool = DuckDuckGoSearchRun(region="us-en")


@tool
def web_search(query: str) -> str:
    """
    Search the web for current information using DuckDuckGo.
    """
    try:
        result = search_tool.run(query)

        if not result:
            return "No search results found."

        return result

    except Exception as e:
        print(f"DuckDuckGo Search Error: {e}")

        return (
            "Web search is temporarily unavailable due to a "
            "network or search provider error. "
            "Please try again later."
        )


# Calculator
@tool
def calculator(
    first_num: float,
    second_num: float,
    operation: str
) -> dict:
    """
    Perform a basic arithmetic operation on two numbers.
    Supported operations: add, sub, mul, div.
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
            "result": result
        }

    except Exception as e:
        return {"error": str(e)}


# Stock Price
@tool
def get_stock_price(symbol: str) -> dict:
    """
    Fetch the latest stock quote using Alpha Vantage.
    Requires ALPHA_VANTAGE_API_KEY in the environment.
    """

    try:
        api_key = os.getenv("ALPHA_VANTAGE_API_KEY")

        if not api_key:
            return {"error": "Alpha Vantage API key is missing."}

        url = "https://www.alphavantage.co/query"

        params = {
            "function": "GLOBAL_QUOTE",
            "symbol": symbol,
            "apikey": api_key
        }

        response = requests.get(
            url,
            params=params,
            timeout=15
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as e:
        return {"error": f"Stock API request failed: {str(e)}"}

    except Exception as e:
        return {"error": str(e)}


# Register tools
tools = [
    web_search,
    get_stock_price,
    calculator
]

llm_with_tools = llm.bind_tools(tools)


# -------------------
# 3. State
# -------------------

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# -------------------
# 4. Nodes
# -------------------

def chat_node(state: ChatState):
    """
    LLM node that may answer or request a tool call.
    """

    messages = state["messages"]

    response = llm_with_tools.invoke(messages)

    return {
        "messages": [response]
    }


tool_node = ToolNode(tools)


# -------------------
# 5. Checkpointer
# -------------------

conn = sqlite3.connect(
    database="chatbot.db",
    check_same_thread=False
)

checkpointer = SqliteSaver(conn=conn)


# -------------------
# 6. Graph
# -------------------

graph = StateGraph(ChatState)

graph.add_node("chat_node", chat_node)
graph.add_node("tools", tool_node)

graph.add_edge(START, "chat_node")

graph.add_conditional_edges(
    "chat_node",
    tools_condition
)

graph.add_edge("tools", "chat_node")

chatbot = graph.compile(
    checkpointer=checkpointer
)


# -------------------
# 7. Helper
# -------------------

def retrieve_all_threads():

    all_threads = set()

    for checkpoint in checkpointer.list(None):

        all_threads.add(
            checkpoint.config["configurable"]["thread_id"]
        )

    return list(all_threads)
