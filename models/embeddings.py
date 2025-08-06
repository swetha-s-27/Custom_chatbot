# models/embeddings.py
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from config.config import GOOGLE_API_KEY
import os

def get_gemini_embedding_model():
    """Initializes and returns the Google Gemini embedding model."""
    
    # This automatically finds the GOOGLE_API_KEY from your environment variables.
    # Make sure the environment variable is set before running the app.
    if not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY environment variable not set.")
        
    return GoogleGenerativeAIEmbeddings(model="models/embedding-001")