from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

MODEL = "qwen3-embedding:0.6b"
CHROMA_DIR = Path("chroma")


def get_store(collection: str) -> Chroma:
    return Chroma(
        collection_name=collection,
        persist_directory=str(CHROMA_DIR),
        embedding_function=OllamaEmbeddings(model=MODEL),
    )


def drop_collection(collection: str) -> None:
    get_store(collection).delete_collection()


def add_passages(collection: str, rows, batch: int = 32) -> None:
    store = get_store(collection)
    for start in range(0, len(rows), batch):
        docs, ids = [], []
        for pid in range(start, min(start + batch, len(rows))):
            filename, page, text = rows[pid]
            docs.append(Document(
                page_content=text,
                metadata={"filename": filename, "page": page, "passage_id": pid},
            ))
            ids.append(str(pid))
        store.add_documents(docs, ids=ids)