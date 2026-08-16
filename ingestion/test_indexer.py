import os
import sys

# Ensure root folder is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ingestion.document_loader import DocumentLoader
from ingestion.chunker import TextChunker
from ingestion.indexer import VectorIndexer

def main():
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    pdf_path = os.path.join(root_dir, "doc", "CoinCrypto_Customer_Care_Support_Policy.pdf")

    print("==================================================")
    print("      EMBEDDING & VECTOR INDEXER TEST RUNNER      ")
    print("==================================================")

    if not os.path.exists(pdf_path):
        print(f"[ERROR] PDF not found at {pdf_path}")
        return

    # Step 1: Load Document
    print(f"\n1. Loading document: {pdf_path}")
    loader = DocumentLoader(strip_headers_footers=True)
    doc = loader.load_document(pdf_path)
    print(f"   [SUCCESS] Loaded {doc.metadata['file_name']} ({len(doc.text)} characters).")

    # Step 2: Chunk Document
    print("\n2. Chunking document (chunk_size=1000, chunk_overlap=150)...")
    chunker = TextChunker(chunk_size=1000, chunk_overlap=150)
    chunks = chunker.split_document(doc)
    print(f"   [SUCCESS] Created {len(chunks)} chunks.")

    # Step 3: Embed & Index into ChromaDB
    print("\n3. Generating embeddings & storing in ChromaDB...")
    indexer = VectorIndexer(collection_name="policy_documents")
    result = indexer.add_chunks(chunks)
    print(f"   [SUCCESS] Indexed {result['added_count']} chunks into collection '{result['collection_name']}'.")
    print(f"   Total collection count: {result['total_collection_count']} vectors.")

    # Step 4: Test Semantic Search Queries
    test_queries = [
        "What is the procedure for regulatory complaints?",
        "Are support staff allowed to give financial or investment advice?",
        "How fast must a data breach be reported to the DPO?"
    ]

    print("\n--------------------------------------------------")
    print("            SEMANTIC QUERY TESTING                ")
    print("--------------------------------------------------")

    for q_idx, query in enumerate(test_queries, 1):
        print(f"\n[Query {q_idx}]: \"{query}\"")
        matches = indexer.query(query, n_results=2)

        for m_idx, match in enumerate(matches, 1):
            print(f"  Match {m_idx} (Similarity Score: {match['similarity_score']}, Chunk ID: {match['chunk_id']}):")
            print("  ------------------------------------------------")
            # Show preview of matched chunk text
            preview = match['text'].replace('\n', ' ')
            if len(preview) > 250:
                preview = preview[:250] + "..."
            print(f"  \"{preview}\"\n")

    print("==================================================")
    print("   EMBEDDING & INDEXING PIPELINE COMPLETED!      ")
    print("==================================================")

if __name__ == "__main__":
    main()
