# setup.py
import os
# Import the correct function for handling PDFs
from rag_helper import create_vector_store_from_pdf, save_vector_store

# --- Configuration ---
# Get the directory where the script is located (the 'utils' folder)
script_dir = os.path.dirname(__file__)

# Path to the PDF in the parent directory (main folder)
pdf_name = "RBI_ANNUAL_REPORT.pdf"# Make sure to use your actual PDF name
SOURCE_DOCUMENT_PATH = os.path.join(script_dir, '..', pdf_name)
FAISS_INDEX_PATH = "faiss_index"

if __name__ == '__main__':
    print("Starting the setup process...")
    
    if not os.path.exists(SOURCE_DOCUMENT_PATH):
        print(f"ERROR: Source document not found at '{SOURCE_DOCUMENT_PATH}'")
    else:
        # Create the vector store by calling the PDF-specific function
        vector_store = create_vector_store_from_pdf(SOURCE_DOCUMENT_PATH)
        
        if vector_store:
            # Save the created vector store
            save_vector_store(vector_store, FAISS_INDEX_PATH)
            print(f"Setup complete. FAISS index saved to '{FAISS_INDEX_PATH}'")
        else:
            print("Failed to create the vector store. Please check the logs.")