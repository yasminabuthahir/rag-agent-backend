"""
Prompt engineering layer.
Implements zero-shot, few-shot, and chain-of-thought strategies.
"""
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


# ---------- Zero-shot RAG prompt ----------
ZERO_SHOT_RAG = ChatPromptTemplate.from_messages([
    ("system", """You are a precise AI assistant. Answer the user's question
using ONLY the context provided below. If the answer is not in the context,
say "I don't have enough information to answer that."

Context:
{context}"""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])


# ---------- Few-shot RAG prompt ----------
FEW_SHOT_RAG = ChatPromptTemplate.from_messages([
    ("system", """You are a precise AI assistant. Answer questions using only
the provided context. Here are examples of good answers:

Example 1:
Context: "The system processes 30 frames per second."
Question: "What is the FPS?"
Answer: "The system processes 30 frames per second."

Example 2:
Context: "Deployment requires Docker 20.x or higher."
Question: "What Docker version is needed?"
Answer: "Docker 20.x or higher is required for deployment."

Now answer using this context:
{context}"""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])


# ---------- Chain-of-thought prompt ----------
CHAIN_OF_THOUGHT_RAG = ChatPromptTemplate.from_messages([
    ("system", """You are a precise AI assistant. When answering, follow
these steps explicitly:
1. Identify the key question being asked
2. Locate relevant information in the context
3. Reason step by step before giving your final answer
4. State your final answer clearly

Context:
{context}"""),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])


# ---------- Agent system prompt ----------
AGENT_SYSTEM_PROMPT = """You are an intelligent AI agent with access to tools.
Your job is to answer user questions accurately by:
1. Deciding which tool (if any) to use
2. Using the tool to gather information
3. Synthesising a clear, accurate answer

Always be factual. If you don't know something, say so.
Never make up information."""


PROMPT_STRATEGIES = {
    "zero_shot": ZERO_SHOT_RAG,
    "few_shot": FEW_SHOT_RAG,
    "chain_of_thought": CHAIN_OF_THOUGHT_RAG
}