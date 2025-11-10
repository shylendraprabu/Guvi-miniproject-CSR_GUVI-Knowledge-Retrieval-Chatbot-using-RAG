# =========================================
# GUVI Knowledge Retrieval Chatbot — Streamlit App
# =========================================

# Fix for Python import path (so src/ modules can be found)
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# --- Standard imports ---
import streamlit as st
from pathlib import Path
from dotenv import load_dotenv

# --- Local module imports ---
from src.scrape import load_text_files
from src.preprocess import preprocess_docs
from src.chunker import chunk_and_save
from src.embedder import build_index
from src.rag_pipeline import RAGPipeline

# --- Environment setup ---
load_dotenv()
HF_API_KEY = os.getenv("")
HF_API_KEY = os.getenv("")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# --- Streamlit page setup ---
st.set_page_config(page_title="GUVI RAG Chatbot", layout="wide")
st.title("🤖 GUVI Knowledge Retrieval Chatbot (RAG-powered)")

# --- Sidebar Controls ---
col1, col2 = st.columns([3, 1])

with col2:
    st.header("⚙️ Controls")
    build_btn = st.button("🔧 Build Index")
    top_k = st.slider("Top-k retrieval", min_value=1, max_value=8, value=4)
    hf_key_input = st.text_input("HuggingFace API key (optional)", type="password", value=HF_API_KEY or "")
    openai_key_input = st.text_input("OpenAI API key (optional)", type="password", value=OPENAI_API_KEY or "")

# --- Session state ---
if "built" not in st.session_state:
    st.session_state.built = False
if "history" not in st.session_state:
    st.session_state.history = []

DATA_RAW = Path("data/raw")

# --- Sidebar info ---
if not DATA_RAW.exists():
    st.warning("⚠️ No data/raw directory found. Create 'data/raw/' and add .txt files first.")
else:
    txts = list(DATA_RAW.glob("*.txt"))
    st.sidebar.markdown("### 📚 Data Files Found:")
    for t in txts:
        st.sidebar.write("-", t.name)

# --- Build Index Button ---
if build_btn:
    if not txts:
        st.error("No .txt files found in data/raw/. Please add GUVI text files first.")
    else:
        st.info("🔄 Loading and processing raw text files...")
        docs = load_text_files("data/raw")
        docs = preprocess_docs(docs)
        n_chunks = chunk_and_save(docs)
        st.info(f"📄 Created {n_chunks} text chunks. Building embeddings and FAISS index (please wait)...")
        res = build_index()
        st.session_state.built = True
        st.success(f"✅ Index built successfully with {res['n_vectors']} vectors!")

# --- Auto-detect built index ---
if Path("embeddings/index.faiss").exists():
    st.session_state.built = True

# --- Chat Interface ---
if st.session_state.built:
    st.markdown("---")
    st.header("💬 Ask me anything about GUVI content!")

    query = st.text_input("Your question:", placeholder="e.g., What is GUVI Zen Class?")
    if st.button("🚀 Send", key="send"):
        if not query.strip():
            st.warning("Please type a question first.")
        else:
            st.info("🤖 Retrieving information and generating an answer...")
            rag = RAGPipeline(
                hf_api_key=hf_key_input or None,
                openai_api_key=openai_key_input or None
            )
            result = rag.answer(query, k=top_k)
            st.session_state.history.append({
                "query": query,
                "answer": result["answer"],
                "retrieved": result["retrieved"]
            })

    # --- Chat history display ---
    for item in reversed(st.session_state.history):
        st.markdown(f"**🧠 Q:** {item['query']}")
        st.markdown(f"**💡 A:** {item['answer']}")
        with st.expander("🔍 View Retrieved Context"):
            for r in item["retrieved"]:
                st.markdown(f"- **{r['source']}** (score: {r['score']:.3f}) — {r['text'][:400]}...")
        st.write("---")

else:
    st.info("👋 Click 'Build Index' after adding .txt files to start chatting.")
