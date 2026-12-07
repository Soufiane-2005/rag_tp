import hashlib
import io
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from embeddings import MODEL, add_passages, drop_collection, get_store
from ingest import extract_rows

CHAT_MODEL = "qwen3.5:4b"
DB_PATH = "index.db"
MAX_BYTES = 25 * 1024 * 1024
MAX_PAGES = 500
MAX_PASSAGES = 3000

ABSTAIN = "The excerpts do not contain enough information to answer this question."
SYSTEM_PROMPT = f"""You answer questions using ONLY the numbered excerpts provided.
Rules:
- Cite every claim with the excerpt ID in square brackets, for example [12].
- Do not use outside knowledge and do not guess.
- If the excerpts do not contain the answer, reply exactly: {ABSTAIN}"""

app = FastAPI(title="Local RAG Lab")


def db() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init_db() -> None:
    with closing(db()) as con:
        con.execute("CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY, value TEXT)")
        con.execute("""CREATE TABLE IF NOT EXISTS docs(
            collection TEXT PRIMARY KEY, filename TEXT, pages INTEGER,
            passages INTEGER, model TEXT)""")
        con.commit()


init_db()


def active() -> dict | None:
    with closing(db()) as con:
        row = con.execute("SELECT d.* FROM state s JOIN docs d ON d.collection = s.value "
                          "WHERE s.key = 'active'").fetchone()
    return dict(row) if row else None


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    mode: Literal["dense"] = "dense"
    k: int = Field(4, ge=1, le=10)


@app.post("/index")
def index_pdf(file: UploadFile = File(...)):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File exceeds the 25 MiB limit.")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "That does not look like a PDF.")
    filename = Path(file.filename or "upload.pdf").name
    try:
        rows, pages = extract_rows(io.BytesIO(data), filename, MAX_PAGES)
    except ValueError as e:
        raise HTTPException(413, str(e))
    except Exception as e:
        raise HTTPException(400, f"Could not read the PDF: {e}")
    if not rows:
        raise HTTPException(422, "No selectable text found. Scanned PDFs need OCR.")
    if len(rows) > MAX_PASSAGES:
        raise HTTPException(413, f"{len(rows)} passages exceeds the {MAX_PASSAGES} limit. Split the document.")

    collection = "doc_" + hashlib.sha256(data).hexdigest()[:16]
    try:
        drop_collection(collection)
        add_passages(collection, rows)
    except Exception as e:
        raise HTTPException(503, f"Embedding failed. Is Ollama running with {MODEL}? ({e})")

    with closing(db()) as con:
        con.execute("INSERT OR REPLACE INTO docs VALUES (?, ?, ?, ?, ?)",
                    (collection, filename, pages, len(rows), MODEL))
        con.execute("INSERT OR REPLACE INTO state VALUES ('active', ?)", (collection,))
        con.commit()
    return {"filename": filename, "collection": collection, "pages": pages, "passages": len(rows)}


@app.get("/status")
def status():
    return active() or {}


def run_retrieval(q: Query) -> dict:
    info = active()
    if not info:
        raise HTTPException(503, "No active index. Upload and index a PDF first.")
    if info["model"] != MODEL:
        raise HTTPException(409, "The embedding model changed since indexing. Rebuild the index.")
    try:
        results = get_store(info["collection"]).similarity_search_with_score(q.question, k=q.k)
    except Exception as e:
        raise HTTPException(503, f"Search failed. Is Ollama running with {MODEL}? ({e})")
    passages = [{
        "source_id": int(d.metadata["passage_id"]),
        "filename": d.metadata["filename"],
        "page": d.metadata["page"],
        "excerpt": d.page_content,
        "distance": round(float(score), 4),   # lower = closer
    } for d, score in results]
    return {"passages": passages, "run": {"k": q.k, "filename": info["filename"]}}


@app.post("/retrieve")
def retrieve(q: Query):
    return run_retrieval(q)


def clean(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


@app.post("/ask")
def ask(q: Query):
    result = run_retrieval(q)
    passages = result["passages"]
    context = "\n\n".join(f"[{p['source_id']}] ({p['filename']}, page {p['page']})\n{p['excerpt']}"
                          for p in passages)
    llm = ChatOllama(model=CHAT_MODEL, temperature=0,reasoning=False ,client_kwargs={"timeout": None})
    try:
        reply = llm.invoke([("system", SYSTEM_PROMPT),
                            ("human", f"Excerpts:\n\n{context}\n\nQuestion: {q.question}")])
    except Exception as e:
        raise HTTPException(503, f"Generation failed. Is Ollama running with {CHAT_MODEL}? ({e})")

    answer = clean(reply.content if isinstance(reply.content, str) else str(reply.content))
    cited = sorted({int(n) for group in re.findall(r"\[([\d,\s]+)\]", answer)
                    for n in re.findall(r"\d+", group)})
    allowed = {p["source_id"] for p in passages}
    if "do not contain enough information" in answer.lower() and not cited:
        verdict = "abstained"
    elif not cited or set(cited) - allowed:
        verdict = "rejected"      # no citations, or citations to passages that were not retrieved
    else:
        verdict = "answered"
    return {"answer": answer, "status": verdict, "cited_ids": cited, **result}