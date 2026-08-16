"""
Standalone Embedding Generator Module for RAG Pipeline.

Provides a unified interface for generating vector embeddings using:
1. OpenAI API (`text-embedding-3-small` or specified model) if OPENAI_API_KEY is available.
2. Local Sentence-Transformers / ONNX model fallback when running offline or without an API key.
"""

import os
from typing import List, Dict, Any, Union, Optional
from dotenv import load_dotenv

load_dotenv()

# Optional import for OpenAI
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

# Optional import for ChromaDB built-in embedding functions as local fallback
try:
    from chromadb.utils import embedding_functions
except ImportError:
    embedding_functions = None


class EmbeddingGenerator:
    """
    Unified vector embedding generator.
    """

    def __init__(self, model_name: str = "text-embedding-3-small"):
        """
        Initialize the EmbeddingGenerator.

        Args:
            model_name (str): OpenAI embedding model name. Defaults to 'text-embedding-3-small'.
        """
        self.model_name = model_name
        self.openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.use_openai = bool(
            self.openai_key 
            and self.openai_key != "your_openai_api_key_here" 
            and OpenAI is not None
        )

        if self.use_openai and OpenAI is not None:
            print(f"[EmbeddingGenerator] Initialized with OpenAI model: '{self.model_name}'")
            self.client = OpenAI(api_key=self.openai_key)
        else:
            print("[EmbeddingGenerator] OpenAI key not found/placeholder. Using local default embedding model (all-MiniLM-L6-v2).")
            if embedding_functions is not None:
                self.fallback_fn = embedding_functions.DefaultEmbeddingFunction()
            else:
                self.fallback_fn = None

    def embed_text(self, text: str) -> List[float]:
        """
        Generate a single vector embedding for an input string.

        Args:
            text (str): Input text string.

        Returns:
            List[float]: High-dimensional vector embedding.
        """
        embeddings = self.embed_documents([text])
        return embeddings[0] if embeddings else []

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Generate vector embeddings for a list of text strings.

        Args:
            texts (List[str]): List of input text strings.

        Returns:
            List[List[float]]: Matrix of vector embeddings.
        """
        if not texts:
            return []

        # Sanitize texts (replace empty strings with single space)
        sanitized = [t if t.strip() else " " for t in texts]

        if self.use_openai and hasattr(self, "client"):
            try:
                response = self.client.embeddings.create(
                    input=sanitized,
                    model=self.model_name
                )
                return [data.embedding for data in response.data]
            except Exception as e:
                print(f"[Warning] OpenAI embedding API call failed: {e}. Falling back to local model.")

        # Fallback local embedding generation
        if self.fallback_fn is not None:
            raw_embeddings = self.fallback_fn(sanitized)
            return [list(vec) for vec in raw_embeddings]
        else:
            raise RuntimeError("No valid embedding provider available. Please install openai or chromadb.")

    def get_embedding_dimension(self) -> int:
        """
        Return the dimensionality of the generated vector embeddings.
        """
        sample_vec = self.embed_text("sample dimension check")
        return len(sample_vec)
