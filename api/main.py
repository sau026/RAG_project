"""
RAG Pipeline REST API — FastAPI Application.

Endpoints:
    POST /ingest     — Upload & index a document into ChromaDB
    POST /query      — Ask a question and receive grounded answers + citations
    GET  /collections — List all stored ChromaDB collections and their stats
    GET  /health     — API health check
"""

import os
import sys
import shutil
import tempfile
import json
import asyncio


from fastapi import FastAPI, File, UploadFile, HTTPException, Form, Header
from fastapi.responses import StreamingResponse

# Import memory utilities
from memory.db import get_history, add_turn, init_db, purge_session
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional

# Ensure project root is in Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ingestion.document_loader import DocumentLoader
from ingestion.chunker import TextChunker
from ingestion.indexer import VectorIndexer
from retrieval.retriever import Retriever
from generation.rag_generator import RAGGenerator

# ---------------------------------------------------------------------------
# App Setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="RAG Pipeline API",
    description="Retrieval-Augmented Generation API — ingest documents and query them using AI.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Allow CORS for all origins (adjust for production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup_event():
    init_db()

# ---------------------------------------------------------------------------
# Shared Instances
# ---------------------------------------------------------------------------

_indexer_cache: dict = {}


def get_indexer(collection_name: str) -> VectorIndexer:
    """Return cached or new VectorIndexer for the given collection."""
    if collection_name not in _indexer_cache:
        _indexer_cache[collection_name] = VectorIndexer(collection_name=collection_name)
    return _indexer_cache[collection_name]


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Natural language question to ask.")
    collection_name: str = Field("policy_documents", description="ChromaDB collection to query.")
    n_results: int = Field(4, ge=1, le=20, description="Number of top chunks to retrieve.")
    min_similarity_score: float = Field(0.0, ge=0.0, le=1.0, description="Minimum similarity threshold.")


class Citation(BaseModel):
    citation_label: str
    file_name: str
    chunk_id: str
    similarity_score: float


class QueryResponse(BaseModel):
    query: str
    answer: str
    citations: list[Citation]
    retrieved_count: int
    model_used: str
    collection_name: str


class IngestResponse(BaseModel):
    status: str
    file_name: str
    chunks_indexed: int
    collection_name: str
    total_collection_count: int


class CollectionInfo(BaseModel):
    name: str
    total_chunks: int
    persist_directory: str


class CollectionsResponse(BaseModel):
    total_collections: int
    collections: list[CollectionInfo]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", tags=["Health"])
def health_check():
    """Returns API health status."""
    return {"status": "ok", "service": "RAG Pipeline API", "version": "1.0.0"}


@app.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_document(
    file: UploadFile = File(..., description="PDF or TXT document to ingest."),
    collection_name: str = Form("policy_documents", description="ChromaDB collection to index into."),
    chunk_size: int = Form(1000, ge=100, le=5000, description="Max characters per chunk."),
    chunk_overlap: int = Form(150, ge=0, le=500, description="Character overlap between chunks.")
):
    """
    Upload and index a document into ChromaDB.

    Accepts PDF or plain text files. The document is loaded, split into chunks,
    embedded, and stored in the specified ChromaDB collection.
    """
    # Validate file type
    allowed_types = {"application/pdf", "text/plain"}
    allowed_extensions = {".pdf", ".txt"}
    file_ext = os.path.splitext(file.filename or "")[1].lower()

    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file_ext}'. Allowed: .pdf, .txt"
        )

    # Save uploaded file to a temp location
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
            shutil.copyfileobj(file.file, tmp_file)
            tmp_path = tmp_file.name
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded file: {e}")

    try:
        # Load
        loader = DocumentLoader(strip_headers_footers=True)
        doc = loader.load_document(tmp_path)

        # Override source file name so metadata reflects the original uploaded name
        doc.metadata["file_name"] = file.filename or os.path.basename(tmp_path)
        doc.metadata["source"] = file.filename or os.path.basename(tmp_path)

        # Chunk
        chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        chunks = chunker.split_document(doc)

        if not chunks:
            raise HTTPException(status_code=422, detail="No text content could be extracted from the document.")

        # Index
        indexer = get_indexer(collection_name)
        result = indexer.add_chunks(chunks)

        return IngestResponse(
            status="success",
            file_name=file.filename or "unknown",
            chunks_indexed=result["added_count"],
            collection_name=result["collection_name"],
            total_collection_count=result["total_collection_count"]
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")
    finally:
        os.unlink(tmp_path)


@app.post("/query", tags=["Query"])
async def query_documents(request: QueryRequest, x_session_id: Optional[str] = Header(None, alias="X-Session-ID")):

    """
    Query indexed documents and receive a grounded AI-generated answer.

    Retrieves the most relevant chunks from ChromaDB, then uses the RAG generator
    to produce a grounded answer with citations referencing source documents.
    """
    try:
        generator = RAGGenerator()

        # Route the query: RETRIEVAL or GENERAL
        route = generator.determine_route(request.query)
        is_general = (route == "GENERAL")

        matched_chunks = []
        formatted_context = ""
        citations = []

        if not is_general:
            indexer = get_indexer(request.collection_name)

            # Check the collection has data
            stats = indexer.get_stats()
            if stats["total_chunks"] == 0:
                raise HTTPException(
                    status_code=404,
                    detail=f"Collection '{request.collection_name}' is empty. Please ingest documents first."
                )

            # Retrieve
            retriever = Retriever(collection_name=request.collection_name, indexer=indexer)
            matched_chunks = retriever.retrieve(
                query_text=request.query,
                n_results=request.n_results,
                min_similarity_score=request.min_similarity_score
            )
            formatted_context = retriever.format_context(matched_chunks)

            # Build citations list
            for idx, chunk in enumerate(matched_chunks, 1):
                meta = chunk.get("metadata", {})
                citations.append({
                    "citation_label": f"[Source {idx}]",
                    "file_name":      meta.get("file_name", "Unknown"),
                    "chunk_id":       chunk.get("chunk_id", ""),
                    "similarity_score": chunk.get("similarity_score", 0.0),
                })

        # Retrieve history if a session ID is provided
        history = []
        if x_session_id:
            history = get_history(x_session_id, limit=5)

        model_used = generator.model_name or generator.active_backend

        async def response_streamer():
            # 1. Send initial info
            yield json.dumps({
                "event": "info",
                "citations": citations,
                "model_used": f"{model_used} (Router: {route})",
                "retrieved_count": len(matched_chunks)
            }) + "\n"

            # Use generator's stream generator to get response tokens
            full_answer = ""
            for token in generator.generate_answer_stream(
                query=request.query,
                context=formatted_context,
                retrieved_chunks=matched_chunks,
                history=history,
                is_general=is_general
            ):
                full_answer += token
                yield json.dumps({
                    "event": "token",
                    "text": token
                }) + "\n"
                # Yield control to the event loop
                await asyncio.sleep(0.001)

            # Persist this turn if a session ID is provided
            if x_session_id:
                chunk_ids = ",".join([c["chunk_id"] for c in citations])
                add_turn(x_session_id, request.query, full_answer, chunk_ids)

            # 2. Send done signal
            yield json.dumps({
                "event": "done"
            }) + "\n"

        return StreamingResponse(response_streamer(), media_type="text/event-stream")

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {e}")


@app.get("/collections", response_model=CollectionsResponse, tags=["Collections"])
def list_collections():
    """
    List all ChromaDB collections with their statistics.
    """
    try:
        import chromadb
        from dotenv import load_dotenv
        load_dotenv()

        persist_dir = os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db")
        client = chromadb.PersistentClient(path=persist_dir)
        cols = client.list_collections()

        collections_info = [
            CollectionInfo(
                name=col.name,
                total_chunks=client.get_collection(col.name).count(),
                persist_directory=persist_dir
            )
            for col in cols
        ]

        return CollectionsResponse(
            total_collections=len(collections_info),
            collections=collections_info
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list collections: {e}")


@app.post("/session/clear", tags=["Session"])
def clear_session(x_session_id: Optional[str] = Header(None, alias="X-Session-ID")):
    """
    Clear the conversation history for the current session.
    """
    try:
        if x_session_id:
            purge_session(x_session_id)
        return {"status": "success", "detail": "Session history cleared."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to clear session: {e}")


@app.get("/session/history", tags=["Session"])
def get_session_history(x_session_id: Optional[str] = Header(None, alias="X-Session-ID")):
    """
    Retrieve the conversation history for the current session.
    """
    try:
        if x_session_id:
            # Retrieve up to 50 turns for UI history reload
            return get_history(x_session_id, limit=50)
        return []
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load history: {e}")
