"""
Model Context Protocol (MCP) — tool definitions.
MCP standardises how AI agents interact with external tools,
databases, and services via a consistent interface.

Architecture: Host (agent) → MCP Client → MCP Server → Tool/Data Source
"""
import json
import sqlite3
import os
from datetime import datetime
from langchain_core.tools import tool

DB_PATH = "agent_memory.db"


def init_tool_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS query_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            query TEXT,
            response TEXT,
            tool_used TEXT,
            timestamp TEXT
        )
    """)
    conn.commit()
    conn.close()


# ---------- MCP Tool Definitions ----------
# Each tool below represents an MCP server endpoint.
# The agent (MCP host) calls these via the MCP client interface.

@tool
def search_knowledge_base(query: str) -> str:
    """
    MCP Tool: Search the ingested document knowledge base.
    Use this to answer questions about uploaded documents.
    Input: natural language query string.
    """
    from app.vector_store import load_vector_store, hybrid_search
    vs = load_vector_store()
    if vs is None:
        return "Knowledge base is empty. Please ingest documents first."
    results = hybrid_search(vs, query)
    if not results:
        return "No relevant information found."
    context = "\n\n---\n\n".join([doc.page_content for doc in results])
    return f"Retrieved context:\n{context}"


@tool
def get_current_datetime(query: str = "") -> str:
    """
    MCP Tool: Get the current date and time.
    Use this when the user asks about the current time or date.
    """
    now = datetime.now()
    return f"Current date and time: {now.strftime('%A, %B %d, %Y at %H:%M:%S')}"


@tool
def calculate(expression: str) -> str:
    """
    MCP Tool: Evaluate a mathematical expression safely.
    Input: a valid Python math expression e.g. '(25 * 4) / 2'.
    """
    try:
        allowed = set("0123456789+-*/.() ")
        if not all(c in allowed for c in expression):
            return "Invalid expression — only basic arithmetic allowed."
        result = eval(expression, {"__builtins__": {}})
        return f"Result: {result}"
    except Exception as e:
        return f"Calculation error: {str(e)}"


@tool
def log_interaction(data: str) -> str:
    """
    MCP Tool: Log a query-response pair to the database.
    Input: JSON string with keys 'query', 'response', 'tool_used'.
    """
    try:
        init_tool_db()
        payload = json.loads(data)
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            "INSERT INTO query_log (query, response, tool_used, timestamp) VALUES (?, ?, ?, ?)",
            (
                payload.get("query", ""),
                payload.get("response", ""),
                payload.get("tool_used", ""),
                datetime.now().isoformat()
            )
        )
        conn.commit()
        conn.close()
        return "Interaction logged successfully."
    except Exception as e:
        return f"Logging error: {str(e)}"


@tool
def summarise_document(topic: str) -> str:
    """
    MCP Tool: Retrieve and summarise document content on a specific topic.
    Input: topic or keyword to focus the summary on.
    """
    from app.vector_store import load_vector_store, hybrid_search
    vs = load_vector_store()
    if vs is None:
        return "No documents ingested yet."
    results = hybrid_search(vs, topic, top_k=6)
    if not results:
        return f"No content found related to '{topic}'."
    combined = " ".join([doc.page_content for doc in results])
    return f"Relevant content on '{topic}':\n{combined[:2000]}"


# All MCP tools registered for agent use
MCP_TOOLS = [
    search_knowledge_base,
    get_current_datetime,
    calculate,
    log_interaction,
    summarise_document
]