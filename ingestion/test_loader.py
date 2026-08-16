import os
import sys

# Ensure root folder is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ingestion.document_loader import DocumentLoader

def main():
    loader = DocumentLoader(strip_headers_footers=True)
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    
    # Target files to test
    target_pdfs = [
        os.path.join(root_dir, "doc", "CoinCrypto_Customer_Care_Support_Policy.pdf"),
        os.path.join(os.path.dirname(__file__), "sample_docs", "sample_doc.pdf")
    ]
    
    print("==================================================")
    print("         PDF DOCUMENT LOADER TEST RUNNER          ")
    print("==================================================")
    
    tested_any = False
    for pdf_path in target_pdfs:
        if os.path.exists(pdf_path):
            tested_any = True
            print(f"\n--- Processing PDF: {os.path.basename(pdf_path)} ---")
            print(f"File Path: {pdf_path}")
            
            doc = loader.load_document(pdf_path)
            
            print(f"\nExtracted Metadata: {doc.metadata}")
            print("\nCleaned Extracted Text:")
            print("--------------------------------------------------")
            print(doc.text)
            print("--------------------------------------------------")
            
    if not tested_any:
        print("No PDF files found to test.")

    # Verify rejection of non-PDF files
    non_pdf_file = os.path.join(os.path.dirname(__file__), "sample_docs", "sample_doc.md")
    if os.path.exists(non_pdf_file):
        print(f"\n--- Verifying Rejection for non-PDF file: {os.path.basename(non_pdf_file)} ---")
        try:
            loader.load_document(non_pdf_file)
            print("[ERROR] Expected ValueError for non-PDF file, but loading succeeded.")
        except ValueError as ve:
            print(f"[SUCCESS] Caught expected error: {ve}")

if __name__ == "__main__":
    main()
