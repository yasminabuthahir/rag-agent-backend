"""
FAISS vector store with hybrid semantic search.
Handles document ingestion, chunking, embedding, and retrieval.
"""
import os
import json
import numpy as np
import faiss
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document


def load_config():
    with open("config.json") as f:
        return json.load(f)


def get_embeddings():
    cfg = load_config()
    return HuggingFaceEmbeddings(
        model_name=cfg["embeddings"]["model"],
        model_kwargs={"device": "cpu"}
    )


def load_documents(file_path: str) -> list[Document]:
    """Load PDF or text documents."""
    ext = os.path.splitext(file_path)[-1].lower()
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    else:
        loader = TextLoader(file_path, encoding="utf-8")
    return loader.load()


def chunk_documents(docs: list[Document]) -> list[Document]:
    """
    Split documents into chunks.
    Semantic chunking strategy: RecursiveCharacterTextSplitter
    respects sentence and paragraph boundaries.
    """
    cfg = load_config()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg["vector_store"]["chunk_size"],
        chunk_overlap=cfg["vector_store"]["chunk_overlap"],
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    return splitter.split_documents(docs)


def build_vector_store(chunks: list[Document]) -> FAISS:
    """Build FAISS index from document chunks."""
    embeddings = get_embeddings()
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store


def save_vector_store(vector_store: FAISS):
    cfg = load_config()
    path = cfg["vector_store"]["index_path"]
    os.makedirs(path, exist_ok=True)
    vector_store.save_local(path)
    print(f"[VectorStore] Saved index to {path}")


def load_vector_store() -> FAISS | None:
    cfg = load_config()
    path = cfg["vector_store"]["index_path"]
    if not os.path.exists(path):
        return None
    embeddings = get_embeddings()
    return FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)


def hybrid_search(vector_store: FAISS, query: str, top_k: int = None) -> list[Document]:
    """
    Hybrid search: semantic similarity + keyword boosting.
    Reranks results by combining vector similarity with keyword overlap.
    """
    cfg = load_config()
    k = top_k or cfg["vector_store"]["top_k"]

    # Semantic search — get more candidates than needed
    candidates = vector_store.similarity_search_with_score(query, k=k * 2)

    # Keyword boosting — boost docs containing exact query terms
    query_terms = set(query.lower().split())
    reranked = []
    for doc, score in candidates:
        content_lower = doc.page_content.lower()
        keyword_hits = sum(1 for term in query_terms if term in content_lower)
        # Lower FAISS score = more similar; subtract keyword boost
        adjusted_score = score - (keyword_hits * 0.05)
        reranked.append((doc, adjusted_score))

    reranked.sort(key=lambda x: x[1])
    return [doc for doc, _ in reranked[:k]]


def ingest_file(file_path: str) -> dict:
    """Full ingestion pipeline: load → chunk → embed → store."""
    print(f"[Ingestion] Loading: {file_path}")
    docs = load_documents(file_path)
    chunks = chunk_documents(docs)
    print(f"[Ingestion] Created {len(chunks)} chunks from {len(docs)} pages")

    existing = load_vector_store()
    if existing:
        embeddings = get_embeddings()
        existing.add_documents(chunks)
        save_vector_store(existing)
    else:
        vs = build_vector_store(chunks)
        save_vector_store(vs)

    return {
        "file": os.path.basename(file_path),
        "pages": len(docs),
        "chunks": len(chunks)
    }