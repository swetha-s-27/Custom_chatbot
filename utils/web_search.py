# utils/web_search.py
import os
import logging
#from config.config import SERPER_API_KEY
from langchain_community.utilities import GoogleSerperAPIWrapper

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def perform_web_search(query: str):
    """
    Performs a web search using the Google Serper API and returns the results.

    Args:
        query (str): The search query.

    Returns:
        str: A formatted string of search results, or an error message.
    """
    try:
        # The SERPER_API_KEY is automatically read by the wrapper from environment variables
        if not os.getenv("SERPER_API_KEY"):
            raise ValueError("SERPER_API_KEY not found in environment variables.")
        
        logger.info(f"Performing web search with Serper for: '{query}'")
        
        # Initialize the Serper wrapper
        search = GoogleSerperAPIWrapper()
        
        # .run() executes the search and returns a formatted string
        results = search.run(query)
        
        return results if results else "No relevant information found from web search."

    except Exception as e:
        logger.error(f"Failed to perform Serper web search: {e}", exc_info=True)
        return f"Error: Could not perform web search. {str(e)}"
