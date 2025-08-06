# utils/rag_helper.py
import logging
import sys
import os
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from models.embeddings import get_gemini_embedding_model as get_embedding_model

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_vector_store_from_pdf(pdf_path: str):
    """Loads a PDF, splits it into chunks, and creates a FAISS vector store."""
    if not os.path.exists(pdf_path):
        logger.error(f"PDF file not found at: {pdf_path}")
        return None
    try:
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        chunks = text_splitter.split_documents(documents)
        embedding_model = get_embedding_model()
        vector_store = FAISS.from_documents(documents=chunks, embedding=embedding_model)
        return vector_store
    except Exception as e:
        logger.error(f"Failed to create vector store from PDF: {e}", exc_info=True)
        return None

def retrieve_relevant_chunks(query: str, vector_store: FAISS, top_k: int = 3):
    """
    Retrieves the most relevant chunks and their similarity scores.
    """
    try:
        # Use similarity_search_with_relevance_scores to get scores
        results_with_scores = vector_store.similarity_search_with_relevance_scores(query, k=top_k)
        
        # Unpack the results into chunks and scores
        relevant_chunks = [doc.page_content for doc, score in results_with_scores]
        scores = [score for doc, score in results_with_scores]
        
        return relevant_chunks, scores
    except Exception as e:
        logger.error(f"Failed to retrieve chunks: {e}", exc_info=True)
        return [], []

def save_vector_store(vector_store: FAISS, store_path: str):
    """Saves a FAISS vector store to the local disk."""
    try:
        vector_store.save_local(store_path)
    except Exception as e:
        logger.error(f"Failed to save vector store: {e}", exc_info=True)

def load_vector_store(store_path: str):
    """Loads a FAISS vector store from the local disk."""
    if not os.path.exists(store_path):
        return None
    try:
        embedding_model = get_embedding_model()
        vector_store = FAISS.load_local(
            store_path,
            embeddings=embedding_model,
            allow_dangerous_deserialization=True
        )
        return vector_store
    except Exception as e:
        logger.error(f"Failed to load vector store: {e}", exc_info=True)
        return None
