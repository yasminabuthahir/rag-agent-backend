"""
FastAPI microservice — exposes all RAG and agent capabilities via REST.
"""
import os
import json
import tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from app.vector_store import ingest_file, load_vector_store, hybrid_search
from app.agent import build_agent, build_rag_chain
from app.evaluator import evaluate_response

app = FastAPI(title="RAG Agent Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Shared agent instance (single session)
_agent = None


def get_agent():
    global _agent
    if _agent is None:
        _agent = build_agent()
    return _agent


# ---------- Health ----------

@app.get("/")
def root():
    return {"status": "running", "service": "RAG Agent Backend"}


@app.get("/health")
def health():
    vs = load_vector_store()
    return {
        "status": "healthy",
        "vector_store_loaded": vs is not None,
        "groq_key_set": bool(os.getenv("GROQ_API_KEY"))
    }


# ---------- Ingestion ----------

@app.post("/ingest")
async def ingest_document(file: UploadFile = File(...)):
    """Upload and ingest a PDF or text file into the vector store."""
    allowed = {".pdf", ".txt", ".md"}
    ext = os.path.splitext(file.filename)[-1].lower()
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type. Allowed: {allowed}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        result = ingest_file(tmp_path)
        result["filename"] = file.filename
        return result
    finally:
        os.unlink(tmp_path)


# ---------- RAG Query ----------

class QueryRequest(BaseModel):
    question: str
    strategy: str = "zero_shot"   # zero_shot | few_shot | chain_of_thought
    evaluate: bool = False


@app.post("/query")
def query_rag(req: QueryRequest):
    """
    Direct RAG query — no agent, no tools.
    Retrieves context from vector store and generates answer.
    Supports prompt strategy selection.
    """
    vs = load_vector_store()
    if vs is None:
        raise HTTPException(400, "No documents ingested. Use /ingest first.")

    chain = build_rag_chain(strategy=req.strategy)
    response = chain.invoke({"input": req.question})

    result = {
        "question": req.question,
        "answer": response,
        "strategy": req.strategy
    }

    if req.evaluate:
        docs = hybrid_search(vs, req.question)
        context = "\n".join([d.page_content for d in docs])
        result["evaluation"] = evaluate_response(req.question, context, response)

    return result


# ---------- Agent ----------

class AgentRequest(BaseModel):
    message: str
    reset_memory: bool = False


@app.post("/agent")
def agent_chat(req: AgentRequest):
    """
    Agentic endpoint — uses LangChain agent with MCP tools and memory.
    Agent decides which tools to use based on the query.
    """
    if req.reset_memory:
        global _agent
        _agent = None

    agent = get_agent()

    try:
        result = agent.invoke({"input": req.message})
        steps = [
            {
                "tool": step[0].tool,
                "input": step[0].tool_input,
                "output": step[1]
            }
            for step in result.get("intermediate_steps", [])
        ]
        return {
            "message": req.message,
            "response": result["output"],
            "tools_used": steps,
            "tool_count": len(steps)
        }
    except Exception as e:
        raise HTTPException(500, str(e))


# ---------- Evaluate ----------

class EvalRequest(BaseModel):
    question: str
    context: str
    response: str


@app.post("/evaluate")
def evaluate(req: EvalRequest):
    """LLM-as-judge evaluation of any AI response."""
    return evaluate_response(req.question, req.context, req.response)


# ---------- Vector store info ----------

@app.get("/index/info")
def index_info():
    """Check vector store status and document count."""
    vs = load_vector_store()
    if vs is None:
        return {"status": "empty", "document_count": 0}
    count = vs.index.ntotal
    return {"status": "loaded", "document_count": count}


@app.delete("/index")
def clear_index():
    """Clear the entire vector store."""
    import shutil
    with open("config.json") as f:
        cfg = json.load(f)
    path = cfg["vector_store"]["index_path"]
    if os.path.exists(path):
        shutil.rmtree(path)
    return {"message": "Vector store cleared."}