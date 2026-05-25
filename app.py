import streamlit as st
from src.ingestor import load_documents, chunk_documents
from src.embedder import build_vector_store, load_vector_store
from src.chain import build_chain
from pathlib import Path

st.set_page_config(page_title="Supply Chain Q&A", page_icon="🚚", layout="wide")
st.title("🚚 Supply Chain Document Q&A")
st.caption("Ask questions about your supply chain documents — powered by RAG + GPT-4o")

# Sidebar: document ingestion
with st.sidebar:
    st.header("Documents")
    uploaded = st.file_uploader("Upload docs (PDF, DOCX, TXT)", accept_multiple_files=True)
    if st.button("Build Knowledge Base") and uploaded:
        Path("data/uploaded").mkdir(parents=True, exist_ok=True)
        for f in uploaded:
            (Path("data/uploaded") / f.name).write_bytes(f.read())
        with st.spinner("Processing documents..."):
            docs = load_documents("data/uploaded")
            chunks = chunk_documents(docs)
            build_vector_store(chunks)
        st.success(f"Indexed {len(chunks)} chunks from {len(docs)} documents")

# Chat
if "chain" not in st.session_state:
    if Path("vectorstore").exists():
        store = load_vector_store()
        st.session_state.chain = build_chain(store)
        st.session_state.messages = []
    else:
        st.info("Upload documents in the sidebar to get started.")
        st.stop()

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            result = st.session_state.chain({"question": prompt})
            answer = result["answer"]
        st.write(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
