import os
import sys
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Ensure parent folder is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

# Load environment variables from .env file
load_dotenv()
#print("GROQ_API_KEY loaded:", os.getenv("GROQ_API_KEY"))


def get_chatgroq_model():
    """Initialize and return the Groq chat model"""
    try:
        api_key = os.getenv("GROQ_API_KEY")
        #print(f"[DEBUG] Loaded API Key: {api_key}")  # <- Add this for debugging

        if not api_key:
            raise ValueError("GROQ_API_KEY not found in environment variables.")

        groq_model = ChatGroq(
            api_key=api_key,
            model="meta-llama/llama-4-scout-17b-16e-instruct",
        )
        return groq_model

    except Exception as e:
        raise RuntimeError(f"Failed to initialize Groq model: {str(e)}")
