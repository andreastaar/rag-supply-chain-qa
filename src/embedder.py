from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS


def build_vector_store(chunks: list, persist_path: str = "vectorstore") -> FAISS:
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    store = FAISS.from_documents(chunks, embeddings)
    store.save_local(persist_path)
    return store


def load_vector_store(persist_path: str = "vectorstore") -> FAISS:
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return FAISS.load_local(persist_path, embeddings, allow_dangerous_deserialization=True)
