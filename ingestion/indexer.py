"""
Vector Indexing & Embedding Module for RAG Pipeline.

This module handles:
    - Embedding generation for DocumentChunk objects.
    - Persistent vector indexing in ChromaDB.
    - Similarity query retrieval against stored embeddings.
"""

import os
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

import chromadb
from chromadb.utils import embedding_functions

try:
    from ingestion.chunker import DocumentChunk
except ImportError:
    from chunker import DocumentChunk

load_dotenv()


class VectorIndexer:
    """
    Handles chunk embedding generation and ChromaDB vector collection management.
    """

    def __init__(
        self,
        collection_name: str = "rag_documents",
        persist_directory: Optional[str] = None,
        embedding_model: str = "text-embedding-3-small"
    ):
        """
        Initialize the VectorIndexer.

        Args:
            collection_name (str): Name of the ChromaDB collection.
            persist_directory (Optional[str]): Directory path to store local ChromaDB database.
            embedding_model (str): OpenAI embedding model name.
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory or os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db")
        self.embedding_model = embedding_model

        # Determine embedding function based on API key availability
        openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        has_valid_openai_key = openai_key and openai_key != "your_openai_api_key_here"

        self.embedding_fn: Any
        if has_valid_openai_key:
            print(f"[VectorIndexer] Using OpenAI Embedding Function ({self.embedding_model}).")
            self.embedding_fn = embedding_functions.OpenAIEmbeddingFunction(
                api_key=openai_key,
                model_name=self.embedding_model
            )
        else:
            print("[VectorIndexer] OpenAI key not found/placeholder. Using Chroma default local embedding function (ONNX all-MiniLM-L6-v2).")
            self.embedding_fn = embedding_functions.DefaultEmbeddingFunction()

        # Initialize ChromaDB persistent client & collection
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(self, chunks: List[DocumentChunk]) -> Dict[str, Any]:
        """
        Embed and index a list of DocumentChunk instances into the ChromaDB collection.

        Args:
            chunks (List[DocumentChunk]): List of DocumentChunk objects to ingest.

        Returns:
            Dict[str, Any]: Ingestion status summary containing count of added chunks.
        """
        if not chunks:
            return {"status": "success", "added_count": 0}

        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas: Any = [chunk.metadata for chunk in chunks]

        # Ingest/Upsert into Chroma collection
        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas
        )

        return {
            "status": "success",
            "added_count": len(chunks),
            "collection_name": self.collection_name,
            "total_collection_count": self.collection.count()
        }

    def query(self, query_text: str, n_results: int = 3) -> List[Dict[str, Any]]:
        """
        Search the collection for chunks matching the query text semantically.

        Args:
            query_text (str): Natural language search query.
            n_results (int): Number of top matching chunks to retrieve.

        Returns:
            List[Dict[str, Any]]: List of matching results containing text, metadata, distance, and score.
        """
        results = self.collection.query(
            query_texts=[query_text],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )

        formatted_results = []
        if results and results.get("ids") and results["ids"][0]:
            ids = results["ids"][0]
            res_docs = results.get("documents")
            res_meta = results.get("metadatas")
            res_dist = results.get("distances")

            documents = res_docs[0] if res_docs is not None else []
            metadatas = res_meta[0] if res_meta is not None else []
            distances = res_dist[0] if res_dist is not None else []

            for i in range(len(ids)):
                distance = distances[i] if i < len(distances) else 0.0
                # Cosine similarity score conversion (1 - distance for cosine space)
                similarity_score = round(1.0 - distance, 4) if distance <= 1.0 else round(1.0 / (1.0 + distance), 4)
                
                formatted_results.append({
                    "chunk_id": ids[i],
                    "text": documents[i] if i < len(documents) else "",
                    "metadata": metadatas[i] if i < len(metadatas) else {},
                    "distance": round(distance, 4),
                    "similarity_score": similarity_score
                })

        return formatted_results

    def get_stats(self) -> Dict[str, Any]:
        """
        Retrieve summary statistics for the underlying Chroma collection.
        """
        return {
            "collection_name": self.collection_name,
            "total_chunks": self.collection.count(),
            "persist_directory": self.persist_directory
        }

    def inspect_collections(self, limit: int = 5) -> Dict[str, Any]:
        """
        List all collections in ChromaDB and retrieve sample records.

        Args:
            limit (int): Maximum number of records to retrieve per collection.

        Returns:
            Dict[str, Any]: Dictionary mapping collection names to sample data.
        """
        collections_info = {}
        for col in self.client.list_collections():
            collection = self.client.get_collection(col.name)
            collections_info[col.name] = collection.get(limit=limit)
        return collections_info


if __name__ == "__main__":
    import chromadb

    persist_dir = os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db")
    client = chromadb.PersistentClient(path=persist_dir)
    print(f"==================================================")
    print(f"  CHROMADB PERSISTENT STORE INSPECTION ({persist_dir})")
    print(f"==================================================")

    collections = client.list_collections()
    if not collections:
        print("No collections found in ChromaDB.")
    else:
        for col in collections:
            collection = client.get_collection(col.name)
            data = collection.get(limit=5)
            print(f"\n📁 Collection Name: '{col.name}' (Total Count: {collection.count()})")
            print("-" * 50)
            
            ids = data.get("ids", [])
            docs = data.get("documents", [])
            metas = data.get("metadatas", [])

            for i in range(len(ids)):
                print(f"  [Item {i+1}] ID: {ids[i]}")
                if metas and i < len(metas):
                    print(f"         Metadata: {metas[i]}")
                if docs and i < len(docs):
                    text_preview = docs[i].replace("\n", " ")
                    if len(text_preview) > 120:
                        text_preview = text_preview[:120] + "..."
                    print(f"         Document: \"{text_preview}\"")
                print()


