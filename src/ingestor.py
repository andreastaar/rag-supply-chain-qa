from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter


LOADERS = {".pdf": PyPDFLoader, ".docx": Docx2txtLoader, ".txt": TextLoader}


def load_documents(docs_dir: str) -> list:
    docs = []
    for path in Path(docs_dir).rglob("*"):
        loader_cls = LOADERS.get(path.suffix.lower())
        if loader_cls:
            docs.extend(loader_cls(str(path)).load())
    return docs


def chunk_documents(docs: list, chunk_size: int = 512, overlap: int = 64) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " "],
    )
    return splitter.split_documents(docs)
