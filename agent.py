"""
AI Sales Intelligence Assistant
--------------------------------

Features:
1. Sales Analytics Tool (Custom Python Tool)
2. Sales Forecast Tool (Custom Python Tool)
3. Currency Exchange Tool (External API)
4. Market News Search Tool (Tavily API)
5. LangGraph Workflow
6. MemorySaver Checkpointing
7. Conditional Tool Routing

Author: Muhammad Raheel Mannan
"""

import os
import requests
import pandas as pd

from typing import TypedDict, Annotated
from datetime import datetime

# LangChain / LangGraph
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver


# ==========================================================
# CUSTOM TOOL #1
# SALES ANALYTICS
# ==========================================================

@tool
def sales_analytics(query: str) -> str:
    """
    Analyze sales data from sales_data.csv

    Examples:
    - Total sales
    - Top customers
    - Top products
    - Regional performance
    """

    try:

        df = pd.read_csv("E:\atomcamp\gitbash\AC_agentic_ai\my_venv\sales_data.csv")

        total_sales = df["Amount"].sum()

        top_customer = (
            df.groupby("Customer")["Amount"]
            .sum()
            .sort_values(ascending=False)
            .head(5)
        )

        top_product = (
            df.groupby("Product")["Amount"]
            .sum()
            .sort_values(ascending=False)
            .head(5)
        )

        region_sales = (
            df.groupby("Region")["Amount"]
            .sum()
            .sort_values(ascending=False)
        )

        return f"""
SALES SUMMARY

Total Sales:
PKR {total_sales:,.0f}

Top Customers:
{top_customer.to_string()}

Top Products:
{top_product.to_string()}

Regional Sales:
{region_sales.to_string()}
"""

    except Exception as e:
        return f"Sales Analytics Error: {e}"


# ==========================================================
# CUSTOM TOOL #2
# SALES FORECAST
# ==========================================================

@tool
def sales_forecast(dummy_input: str = "") -> str:
    """
    Forecast next month's sales.

    Uses simple average monthly sales.
    """

    try:

        df = pd.read_csv("sales_data.csv")

        df["Date"] = pd.to_datetime(df["Date"])

        df["Month"] = df["Date"].dt.to_period("M")

        monthly_sales = (
            df.groupby("Month")["Amount"]
            .sum()
        )

        forecast = monthly_sales.mean()

        return f"""
SALES FORECAST

Predicted Next Month Sales:
PKR {forecast:,.0f}
"""

    except Exception as e:
        return f"Forecast Error: {e}"


# ==========================================================
# EXTERNAL API TOOL #1
# CURRENCY CONVERTER
# ==========================================================

@tool
def get_exchange_rate(base: str, target: str) -> str:
    """
    Currency conversion.

    Example:
    USD -> PKR
    EUR -> USD
    """

    try:

        url = f"https://open.er-api.com/v6/latest/{base.upper()}"

        response = requests.get(url, timeout=10)

        data = response.json()

        rate = data["rates"].get(target.upper())

        if not rate:
            return "Currency not found."

        return f"""
EXCHANGE RATE

1 {base.upper()} = {rate:.4f} {target.upper()}
"""

    except Exception as e:
        return f"Exchange Rate Error: {e}"


# ==========================================================
# OPTIONAL EXTERNAL API TOOL #2
# TAVILY SEARCH
# ==========================================================

def load_tools():

    tools = [
        sales_analytics,
        sales_forecast,
        get_exchange_rate
    ]

    tavily_key = os.getenv("TAVILY_API_KEY")

    if tavily_key:

        from langchain_community.tools.tavily_search import (
            TavilySearchResults
        )

        search_tool = TavilySearchResults(
            max_results=3,
            tavily_api_key=tavily_key
        )

        tools.append(search_tool)

        print("Tavily Search Enabled")

    return tools


# ==========================================================
# STATE DEFINITION
# ==========================================================

class AgentState(TypedDict):

    messages: Annotated[list, add_messages]


# ==========================================================
# SYSTEM PROMPT
# ==========================================================

SYSTEM_PROMPT = """
You are SalesGPT.

You are an AI Sales Intelligence Assistant.

Responsibilities:

- Analyze sales performance
- Identify top customers
- Identify top products
- Compare regions
- Forecast sales
- Convert currencies
- Search market news

Always use tools whenever data analysis
or calculations are required.

Provide business-friendly insights.
"""


# ==========================================================
# BUILD AGENT
# ==========================================================

def build_agent(openai_api_key: str):

    os.environ["OPENAI_API_KEY"] = openai_api_key

    tools = load_tools()

    llm = ChatOpenAI(
        model="gpt-4o",
        temperature=0
    ).bind_tools(tools)

    tool_node = ToolNode(tools)

    memory = MemorySaver()

    # ----------------------------------------
    # AGENT NODE
    # ----------------------------------------

    def agent_node(state):

        messages = [
            SystemMessage(content=SYSTEM_PROMPT)
        ] + state["messages"]

        response = llm.invoke(messages)

        return {
            "messages": [response]
        }

    # ----------------------------------------
    # CONDITIONAL ROUTING
    # ----------------------------------------

    def should_continue(state):

        last_message = state["messages"][-1]

        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "tools"

        return END

    # ----------------------------------------
    # GRAPH
    # ----------------------------------------

    graph = StateGraph(AgentState)

    graph.add_node("agent", agent_node)

    graph.add_node("tools", tool_node)

    graph.set_entry_point("agent")

    graph.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            END: END
        }
    )

    graph.add_edge("tools", "agent")

    compiled_graph = graph.compile(
        checkpointer=memory
    )

    return compiled_graph


# ==========================================================
# CHAT HELPER
# ==========================================================

def chat(agent, user_message, thread_id):

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    result = agent.invoke(
        {
            "messages": [
                HumanMessage(content=user_message)
            ]
        },
        config=config
    )

    return result["messages"][-1].content