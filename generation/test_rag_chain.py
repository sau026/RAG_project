"""
End-to-End RAG Chain Test Runner.

Tests Retriever and RAGGenerator integration on test queries against stored ChromaDB index.
"""

import os
import sys

# Ensure root folder is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from retrieval.retriever import Retriever
from generation.rag_generator import RAGGenerator


def main():
    print("==================================================")
    print("        END-TO-END RAG CHAIN TEST RUNNER          ")
    print("==================================================")

    # Step 1: Initialize Retriever & Generator
    print("\n1. Initializing Retriever & RAG Generator...")
    retriever = Retriever(collection_name="policy_documents")
    generator = RAGGenerator(model_name="gpt-4o-mini")
    print(f"   [SUCCESS] Connected to ChromaDB collection '{retriever.collection_name}'.")

    # Test Queries
    test_queries = [
        "What is the procedure for handling regulatory complaints?",
        "What are the target Service Level Agreements (SLAs) for support tickets?",
        "What is the policy for quantum computing hardware refunds?"  # Unrelated query to test grounding guardrail
    ]

    print("\n--------------------------------------------------")
    print("             EXECUTING RAG PIPELINE               ")
    print("--------------------------------------------------")

    for idx, query in enumerate(test_queries, 1):
        print(f"\n[QUERY {idx}]: \"{query}\"")
        
        # 1. Retrieve
        matched_chunks = retriever.retrieve(query_text=query, n_results=3)
        formatted_context = retriever.format_context(matched_chunks)
        print(f"   ↳ Retrieved {len(matched_chunks)} chunks from ChromaDB.")

        # 2. Generate
        result = generator.generate_answer(
            query=query,
            context=formatted_context,
            retrieved_chunks=matched_chunks
        )

        print(f"   ↳ Generator Model: {result['model_used']}")
        print("\n   [ANSWER]:")
        print("   " + "\n   ".join(result['answer'].split("\n")))

        if result.get("citations"):
            print("\n   [SOURCES & CITATIONS]:")
            for cit in result["citations"]:
                print(f"     • {cit['citation_label']} {cit['file_name']} (Chunk ID: {cit['chunk_id']}, Score: {cit['similarity_score']})")

        print("-" * 50)

    print("\n==================================================")
    print("      RAG CHAIN PIPELINE EXECUTED SUCCESSFULLY!   ")
    print("==================================================")


if __name__ == "__main__":
    main()
