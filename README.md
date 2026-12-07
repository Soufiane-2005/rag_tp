# Lab 2 - Local RAG with Ollama and LangChain

PDF source: Vaswani et al., _Attention Is All You Need_ (save as `attention.pdf`).
[document link](https://arxiv.org/pdf/1706.03762)

## Setup

```bash
ollama pull qwen3-embedding:0.6b
ollama pull qwen3.5:4b

python3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1   #on windows
python -m pip install -r requirements.txt
```

## Run (two terminals)

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
python -m streamlit run ui_streamlit.py --server.address 127.0.0.1
```

## Settings

Chunks: 160-word windows, 32-word overlap, per page.
Embeddings: `qwen3-embedding:0.6b`. Chat: `qwen3.5:4b`.

## Reset

Stop the server, delete `chroma/` and `index.db`.
