import os
import sys

# Ensure root folder is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ingestion.document_loader import DocumentLoader
from ingestion.chunker import TextChunker
from ingestion.embedding import EmbeddingGenerator

def main():
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    pdf_path = os.path.join(root_dir, "doc", "CoinCrypto_Customer_Care_Support_Policy.pdf")

    print("==================================================")
    print("      STANDALONE EMBEDDING GENERATION RUNNER     ")
    print("==================================================")

    if not os.path.exists(pdf_path):
        print(f"[ERROR] PDF file not found at {pdf_path}")
        return

    # Step 1: Load Document
    print(f"\n1. Loading PDF Document: {pdf_path}")
    loader = DocumentLoader(strip_headers_footers=True)
    doc = loader.load_document(pdf_path)
    print(f"   [SUCCESS] Loaded {doc.metadata['file_name']} ({len(doc.text)} characters).")

    # Step 2: Chunk Document
    print("\n2. Chunking Document...")
    chunker = TextChunker(chunk_size=1000, chunk_overlap=150)
    chunks = chunker.split_document(doc)
    print(f"   [SUCCESS] Created {len(chunks)} text chunks.")

    # Step 3: Initialize Embedding Generator
    print("\n3. Initializing EmbeddingGenerator...")
    embedder = EmbeddingGenerator(model_name="text-embedding-3-small")
    
    # Check embedding dimension
    dimension = embedder.get_embedding_dimension()
    print(f"   [SUCCESS] Embedding Dimension Vector Size: {dimension}")

    # Step 4: Generate Embeddings for Chunks
    print(f"\n4. Generating embeddings for all {len(chunks)} chunks...")
    chunk_texts = [chunk.text for chunk in chunks]
    vector_embeddings = embedder.embed_documents(chunk_texts)
    print(f"   [SUCCESS] Successfully generated {len(vector_embeddings)} embeddings!")

    # Step 5: Display Sample Embedding Output
    print("\n--------------------------------------------------")
    print("            SAMPLE EMBEDDING INSPECTION           ")
    print("--------------------------------------------------")
    for i in range(min(3, len(chunks))):
        chunk = chunks[i]
        vector = vector_embeddings[i]
        print(f"\nChunk [{i+1}/{len(chunks)}] ID: {chunk.chunk_id}")
        print(f"Text Preview : \"{chunk.text[:120].replace(chr(10), ' ')}...\"")
        print(f"Vector Size  : {len(vector)} floats")
        print(f"Vector Slice : [{vector[0]:.4f}, {vector[1]:.4f}, {vector[2]:.4f}, {vector[3]:.4f}, ..., {vector[-1]:.4f}]")

    print("\n==================================================")
    print("      EMBEDDING GENERATION COMPLETED SUCCESSFULLY! ")
    print("==================================================")

if __name__ == "__main__":
    main()
