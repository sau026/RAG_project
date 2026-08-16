"""
Retriever Module for RAG Pipeline.

Handles query retrieval from ChromaDB, score filtering, and context formatting
for downstream LLM prompt generation.
"""

import os
import sys
from typing import List, Dict, Any, Optional

# Ensure project root is in Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:
    from ingestion.indexer import VectorIndexer
except ImportError:
    from indexer import VectorIndexer  # type: ignore


class Retriever:
    """
    Retriever class responsible for querying vector store and constructing context blocks.
    """

    def __init__(
        self,
        collection_name: str = "policy_documents",
        indexer: Optional[VectorIndexer] = None,
        persist_directory: Optional[str] = None
    ):
        """
        Initialize Retriever.

        Args:
            collection_name (str): Name of the ChromaDB collection to query.
            indexer (Optional[VectorIndexer]): Pre-instantiated VectorIndexer object.
            persist_directory (Optional[str]): Path to ChromaDB database.
        """
        self.collection_name = collection_name
        self.indexer = indexer or VectorIndexer(
            collection_name=collection_name,
            persist_directory=persist_directory
        )

    def retrieve(
        self,
        query_text: str,
        n_results: int = 4,
        min_similarity_score: float = 0.0
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant text chunks matching the query from ChromaDB.

        Args:
            query_text (str): User natural language question/query.
            n_results (int): Top-K matching items to fetch.
            min_similarity_score (float): Threshold to filter low similarity results.

        Returns:
            List[Dict[str, Any]]: List of matching result dictionaries.
        """
        if not query_text or not query_text.strip():
            return []

        raw_matches = self.indexer.query(query_text=query_text, n_results=n_results)

        # Apply minimum similarity filter if threshold specified
        filtered_matches = [
            match for match in raw_matches
            if match.get("similarity_score", 0.0) >= min_similarity_score
        ]

        return filtered_matches

    def format_context(self, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """
        Format retrieved chunks into a structured context string with source citations.

        Args:
            retrieved_chunks (List[Dict[str, Any]]): Result list from `retrieve()`.

        Returns:
            str: Formatted context block for the LLM prompt.
        """
        if not retrieved_chunks:
            return "No relevant context found in database."

        context_blocks = []
        for idx, chunk in enumerate(retrieved_chunks, 1):
            meta = chunk.get("metadata", {})
            file_name = meta.get("file_name", "Unknown Document")
            chunk_id = chunk.get("chunk_id", f"chunk_{idx}")
            page_count = meta.get("page_count", "N/A")
            score = chunk.get("similarity_score", 0.0)
            text = chunk.get("text", "").strip()

            block = (
                f"[Source {idx}]: {file_name} (Chunk ID: {chunk_id}, Pages: {page_count}, Relevance: {score})\n"
                f"Content:\n{text}"
            )
            context_blocks.append(block)

        return "\n\n--------------------------------------------------\n\n".join(context_blocks)
