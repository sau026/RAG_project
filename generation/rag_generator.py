"""
RAG Answer Generator Module.

Combines user query with retrieved document context and invokes LLM
to produce strictly grounded, fact-based answers with source citations.

LLM Priority:
  1. Google Gemini (if GEMINI_API_KEY is set)
  2. OpenAI (if OPENAI_API_KEY is set)
  3. Local fallback synthesizer (no API key required)
"""

import os
import sys
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

# Ensure project root is in Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

load_dotenv()


class RAGGenerator:
    """
    RAG Generator handles prompt construction and LLM answer generation.
    Supports Google Gemini, OpenAI, and local fallback synthesizer.
    """

    SYSTEM_PROMPT = """You are an expert AI assistant that answers questions based strictly on the provided source documents.

Rules:
1. Answer ONLY using facts from the CONTEXT below — never use outside knowledge.
2. Write a clear, well-structured, and complete answer in natural language paragraphs.
3. Cite sources inline using [Source 1], [Source 2], etc. when referencing specific facts.
4. If the context lacks enough information, say: "I cannot find sufficient information in the provided documents to answer this question."
5. Do not make up, infer, or speculate beyond what the context explicitly states.
"""

    def __init__(self, model_name: Optional[str] = None):
        """
        Initialize RAGGenerator. Auto-detects the best available LLM.

        Args:
            model_name (Optional[str]): Override model name (optional).
        """
        self.gemini_key  = os.getenv("GEMINI_API_KEY", "").strip()
        self.openai_key  = os.getenv("OPENAI_API_KEY", "").strip()

        self.has_gemini  = bool(self.gemini_key and not self.gemini_key.startswith("your_"))
        self.has_openai  = bool(self.openai_key and self.openai_key != "your_openai_api_key_here")

        self.gemini_client  = None
        self.gemini_config  = None
        self.openai_client  = None
        self.active_backend = "fallback"
        self.model_name     = model_name

        # Try Gemini first (google-genai SDK)
        if self.has_gemini:
            try:
                from google import genai
                from google.genai import types

                self.model_name   = model_name or os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
                self.gemini_client = genai.Client(api_key=self.gemini_key)
                self.gemini_config = types.GenerateContentConfig(
                    system_instruction=self.SYSTEM_PROMPT,
                    temperature=0.1,
                )
                self.active_backend = "gemini"
                print(f"[RAGGenerator] Using Google Gemini ({self.model_name}).")
            except Exception as e:
                print(f"[RAGGenerator] Gemini init failed: {e}. Trying OpenAI...")
                self.has_gemini = False

        # Fall back to OpenAI
        if not self.has_gemini and self.has_openai:
            try:
                from openai import OpenAI
                self.model_name    = model_name or "gpt-4o-mini"
                self.openai_client = OpenAI(api_key=self.openai_key)
                self.active_backend = "openai"
                print(f"[RAGGenerator] Using OpenAI ({self.model_name}).")
            except Exception as e:
                print(f"[RAGGenerator] OpenAI init failed: {e}.")
                self.has_openai = False

        if self.active_backend == "fallback":
            print("[RAGGenerator] No LLM API key found. Using local fallback synthesizer.")

    # ------------------------------------------------------------------
    def generate_answer(
        self,
        query: str,
        context: str,
        retrieved_chunks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Generate a grounded answer for the user query using the retrieved context.

        Args:
            query (str): User natural language question.
            context (str): Formatted context string from Retriever.
            retrieved_chunks (List[Dict[str, Any]]): Retrieved source chunk metadata.

        Returns:
            Dict[str, Any]: Answer dict with text, citations, and metadata.
        """
        if not retrieved_chunks or context == "No relevant context found in database.":
            return {
                "query": query,
                "answer": "I cannot find sufficient information in the provided documents to answer this question.",
                "citations": [],
                "model_used": "system-guardrail",
                "retrieved_count": 0,
            }

        user_prompt = f"""CONTEXT:
{context}

QUESTION:
{query}

ANSWER:"""

        answer_text = ""
        model_used  = self.active_backend

        # ---------- Gemini ----------
        if self.active_backend == "gemini":
            try:
                response = self.gemini_client.models.generate_content(
                    model=self.model_name,
                    contents=user_prompt,
                    config=self.gemini_config,
                )
                answer_text = (response.text or "").strip()
                model_used  = self.model_name
            except Exception as e:
                print(f"[RAGGenerator] Gemini API error: {e}. Falling back to synthesizer.")
                answer_text = self._synthesize_fallback(retrieved_chunks)
                model_used  = "fallback-synthesizer"

        # ---------- OpenAI ----------
        elif self.active_backend == "openai":
            try:
                response = self.openai_client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": self.SYSTEM_PROMPT},
                        {"role": "user",   "content": user_prompt},
                    ],
                    temperature=0.1,
                )
                answer_text = response.choices[0].message.content or ""
                model_used  = self.model_name
            except Exception as e:
                print(f"[RAGGenerator] OpenAI API error: {e}. Falling back to synthesizer.")
                answer_text = self._synthesize_fallback(retrieved_chunks)
                model_used  = "fallback-synthesizer"

        # ---------- Local Fallback ----------
        else:
            answer_text = self._synthesize_fallback(retrieved_chunks)
            model_used  = "local-fallback"

        # Build citations list
        citations = []
        for idx, chunk in enumerate(retrieved_chunks, 1):
            meta = chunk.get("metadata", {})
            citations.append({
                "citation_label": f"[Source {idx}]",
                "file_name":      meta.get("file_name", "Unknown"),
                "chunk_id":       chunk.get("chunk_id", ""),
                "similarity_score": chunk.get("similarity_score", 0.0),
            })

        return {
            "query":           query,
            "answer":          answer_text,
            "citations":       citations,
            "model_used":      model_used,
            "retrieved_count": len(retrieved_chunks),
        }

    # ------------------------------------------------------------------
    def _synthesize_fallback(self, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """Produce a minimal answer from raw chunks when no LLM is available."""
        lines = ["Based on the retrieved document excerpts:\n"]
        for idx, chunk in enumerate(retrieved_chunks, 1):
            preview = chunk.get("text", "").strip().replace("\n", " ")
            if len(preview) > 300:
                preview = preview[:300] + "..."
            lines.append(f"[Source {idx}]: {preview}")
        return "\n\n".join(lines)
