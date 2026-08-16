import os
from dotenv import load_dotenv
import chromadb

# Load environment variables
load_dotenv()

def main():
    print("--- RAG Project Setup Verification ---")
    
    # Check .env loading
    openai_key = os.getenv("OPENAI_API_KEY")
    persist_dir = os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db")
    print(f"OPENAI_API_KEY loaded: {'Yes (Masked)' if openai_key and openai_key != 'your_openai_api_key_here' else 'No / Placeholder default'}")
    print(f"ChromaDB Persist Dir: {persist_dir}")
    
    # Initialize ChromaDB client
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_or_create_collection(name="test_collection")
    
    # Add a sample record to ensure Chroma works
    collection.add(
        documents=["This is a test document for RAG environment verification."],
        metadatas=[{"source": "setup_test"}],
        ids=["doc1"]
    )
    
    # Query sample record
    results = collection.query(
        query_texts=["test document"],
        n_results=1
    )
    
    docs = results.get("documents")
    found_doc = docs[0][0] if docs and docs[0] else ""
    print(f"ChromaDB local query successful: Found '{found_doc}'")
    print("Environment setup is fully functional!")

if __name__ == "__main__":
    main()
