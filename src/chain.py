from langchain_openai import ChatOpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory


SYSTEM_PROMPT = """You are a supply chain analyst assistant. Answer questions using only
the provided documents. Always cite your source (document name + page).
If the answer is not in the documents, say so clearly."""


def build_chain(vector_store) -> ConversationalRetrievalChain:
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    memory = ConversationBufferWindowMemory(
        memory_key="chat_history", return_messages=True, k=5
    )
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        verbose=False,
    )
