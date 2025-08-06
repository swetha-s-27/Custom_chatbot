import streamlit as st
import os
import sys
from langchain_core.messages import AIMessage
import nest_asyncio

# Apply the asyncio patch at the very top
nest_asyncio.apply()

# Add project root to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

from models.llm import get_chatgroq_model
from utils.rag_helper import load_vector_store, retrieve_relevant_chunks
from utils.web_search import perform_web_search
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# --- CONFIGURATION ---
FAISS_INDEX_PATH = os.path.join("utils", "faiss_index")
RELEVANCE_THRESHOLD = 0.7 # Lowered threshold for better KB matching

# --- KNOWLEDGE BASE SETUP ---
@st.cache_resource
def load_knowledge_base():
    """
    Loads the FAISS vector store from the pre-built index.
    This is cached to run only once per session.
    """
    vector_store = load_vector_store(FAISS_INDEX_PATH)
    if vector_store is None:
        st.error("Failed to load the knowledge base. Please ensure 'faiss_index' exists.")
    return vector_store

# --- MAIN CHAT INTERFACE ---
def chat_page(_vector_store, response_mode: str):
    """Main chat interface page."""
    st.title("📰 RBIxplain")
    st.markdown("Your AI-powered interpreter for India’s financial heartbeat")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask your banking related query here..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            context = ""
            source = ""
            
            with st.spinner("Searching knowledge base..."):
                # 1. First, try to retrieve from the local knowledge base
                kb_chunks, scores = retrieve_relevant_chunks(prompt, _vector_store)
            
            # 2. Check if the top result is relevant enough
            if scores and scores[0] > RELEVANCE_THRESHOLD:
                st.info(f"✅ Found relevant information in the Knowledge Base (Score: {scores[0]:.2f}).")
                with st.spinner("Generating answer..."):
                    context = "\n---\n".join(kb_chunks)
                    source = "Knowledge Base"
            else:
                # 3. If not relevant, perform a web search
                top_score_str = f"{scores[0]:.2f}" if scores else "N/A"
                st.warning(f"⚠️ Knowledge Base content wasn't relevant enough (Top score: {top_score_str}). Searching the web...")
                with st.spinner("Searching the web..."):
                    context = perform_web_search(prompt)
                    source = "Web Search"

            with st.spinner("Generating final answer..."):
                # 4. Generate the final answer prompt based on the selected mode
                base_prompt = f"""
                You are a helpful AI assistant. Answer the user's question based on the following context from a {source}.

                CONTEXT:
                {context}

                QUESTION:
                {prompt}
                """
                
                if response_mode == "Concise":
                    final_prompt = base_prompt + "\n\nINSTRUCTION: Your response must be concise and to the point."
                else: # Detailed
                    final_prompt = base_prompt + "\n\nINSTRUCTION: Provide a comprehensive and detailed response."
                
                llm = get_chatgroq_model()
                response = llm.invoke(final_prompt).content
                st.markdown(response)
        
        st.session_state.messages.append({"role": "assistant", "content": response})

# --- MAIN APPLICATION LOGIC ---
def main():
    st.set_page_config(page_title="RBIxplain", page_icon="📰", layout="centered")
    
    vector_store = load_knowledge_base()
    
    with st.sidebar:
        st.title("⚙️ Controls")
        st.markdown("Adjust the chatbot's behavior.")
        
        response_mode = st.radio(
            "Response Mode:",
            ("Detailed", "Concise"),
            index=0,
            help="Choose 'Detailed' for in-depth answers or 'Concise' for brief summaries."
        )
        
        st.divider()
        
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if vector_store is None:
        return

    chat_page(vector_store, response_mode)

if __name__ == "__main__":
    main()
