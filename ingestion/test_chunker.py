import os
import sys

# Ensure root folder is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ingestion.document_loader import DocumentLoader
from ingestion.chunker import TextChunker

def main():
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    pdf_path = os.path.join(root_dir, "doc", "CoinCrypto_Customer_Care_Support_Policy.pdf")

    print("==================================================")
    print("         DOCUMENT CHUNKER TEST RUNNER             ")
    print("==================================================")

    if not os.path.exists(pdf_path):
        print(f"[ERROR] Sample PDF not found at {pdf_path}")
        return

    # Step 1: Load Document
    print(f"\n1. Loading document from: {pdf_path}")
    loader = DocumentLoader(strip_headers_footers=True)
    doc = loader.load_document(pdf_path)
    print(f"   [SUCCESS] Loaded Document. Total Text Length: {len(doc.text)} characters.")

    # Step 2: Initialize Chunker
    chunk_size = 800
    chunk_overlap = 150
    print(f"\n2. Initializing TextChunker (chunk_size={chunk_size}, chunk_overlap={chunk_overlap})...")
    chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    # Step 3: Chunk Document
    chunks = chunker.split_document(doc)
    print(f"   [SUCCESS] Document split into {len(chunks)} chunks.\n")

    # Step 4: Display Chunks Inspection
    print("--------------------------------------------------")
    print("               CHUNK INSPECTION                   ")
    print("--------------------------------------------------")

    for idx, chunk in enumerate(chunks[:5]):  # Print first 5 chunks for inspection
        print(f"\n--- [CHUNK {idx+1}/{len(chunks)}] ID: {chunk.chunk_id} ---")
        print(f"Metadata: {chunk.metadata}")
        print("Content Preview:")
        print("<<<")
        print(chunk.text[:300] + ("..." if len(chunk.text) > 300 else ""))
        print(">>>")

    if len(chunks) > 5:
        print(f"\n... and {len(chunks) - 5} more chunks omitted for brevity.")

    # Summary Statistics
    char_lengths = [len(c.text) for c in chunks]
    avg_len = sum(char_lengths) / len(char_lengths) if char_lengths else 0
    max_len = max(char_lengths) if char_lengths else 0
    min_len = min(char_lengths) if char_lengths else 0

    print("\n--------------------------------------------------")
    print("               SUMMARY STATISTICS                 ")
    print("--------------------------------------------------")
    print(f"Total Chunks Generated : {len(chunks)}")
    print(f"Average Chunk Length   : {avg_len:.1f} characters")
    print(f"Max Chunk Length       : {max_len} characters")
    print(f"Min Chunk Length       : {min_len} characters")
    print("--------------------------------------------------")

if __name__ == "__main__":
    main()
