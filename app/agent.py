"""
LangChain agent with tool calling, memory, and MCP tool integration.
Supports multi-agent orchestration pattern via tool routing.
"""
import json
from langchain_groq import ChatGroq
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain.memory import ConversationBufferWindowMemory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from app.mcp_server import MCP_TOOLS
from app.prompt_templates import PROMPT_STRATEGIES


def load_config():
    with open("config.json") as f:
        return json.load(f)


def get_llm():
    cfg = load_config()
    return ChatGroq(
        model=cfg["llm"]["model"],
        temperature=cfg["llm"]["temperature"],
        max_tokens=cfg["llm"]["max_tokens"]
    )


def build_agent(memory_window: int = None):
    """
    Build a LangChain agent with:
    - Groq LLM (LLaMA 3)
    - MCP tools (search, calculate, datetime, log, summarise)
    - Conversation memory (sliding window)
    - Tool calling capability
    """
    cfg = load_config()
    window = memory_window or cfg["agent"]["memory_window"]

    llm = get_llm()

    # Agent prompt with tool calling support
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an intelligent AI agent with access to tools.
Use the available tools to answer questions accurately.
Always prefer searching the knowledge base for document-related questions.
Think step by step before responding.
If you cannot find the answer, say so clearly."""),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad")
    ])

    # Memory — sliding window keeps last N exchanges
    memory = ConversationBufferWindowMemory(
        k=window,
        memory_key="chat_history",
        return_messages=True,
        output_key="output"
    )

    agent = create_tool_calling_agent(llm, MCP_TOOLS, prompt)

    executor = AgentExecutor(
        agent=agent,
        tools=MCP_TOOLS,
        memory=memory,
        max_iterations=cfg["agent"]["max_iterations"],
        verbose=True,
        return_intermediate_steps=True,
        handle_parsing_errors=True
    )

    return executor


def build_rag_chain(strategy: str = "zero_shot"):
    from langchain_core.runnables import RunnableLambda
    from langchain_core.output_parsers import StrOutputParser
    from app.vector_store import load_vector_store, hybrid_search

    llm = get_llm()
    prompt = PROMPT_STRATEGIES.get(strategy, PROMPT_STRATEGIES["zero_shot"])

    def retrieve_context(inputs):
        vs = load_vector_store()
        if vs is None:
            return {**inputs, "context": "No documents ingested.", "chat_history": []}
        docs = hybrid_search(vs, inputs["input"])
        context = "\n\n".join([d.page_content for d in docs])
        return {**inputs, "context": context, "chat_history": []}

    chain = RunnableLambda(retrieve_context) | prompt | llm | StrOutputParser()
    return chain