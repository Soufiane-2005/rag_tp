import requests
import streamlit as st

API = "http://127.0.0.1:8000"

st.set_page_config(page_title="Local RAG Lab", layout="wide")
st.title("Local RAG with Ollama and LangChain")


def api(method: str, path: str, timeout=None, **kwargs):
    try:
        r = requests.request(method, API + path, timeout=timeout, **kwargs)
    except requests.RequestException as e:
        st.error(f"Cannot reach the backend at {API}. Is uvicorn running? ({e})")
        return None
    if not r.ok:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        st.error(f"{r.status_code}: {detail}")
        return None
    return r.json()


st.header("1. Index a PDF")
uploaded = st.file_uploader("Choose a local PDF", type="pdf")
if st.button("Index PDF", disabled=uploaded is None):
    with st.spinner("Extracting, embedding and indexing..."):
        info = api("post", "/index", timeout=1800,
                   files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")})
    if info:
        st.success(f"Indexed {info['filename']}: {info['pages']} pages, {info['passages']} passages.")

active = api("get", "/status", timeout=10)
if active:
    st.info(f"Active source: **{active['filename']}** ({active['passages']} passages)")
else:
    st.warning("No active index yet.")

st.header("2. Ask a question")
question = st.text_input("Question", placeholder="Why does the decoder mask future positions?")
col1, col2 = st.columns(2)
with col1:
    k = st.number_input("Passages", min_value=1, max_value=10, value=4)
with col2:
    output = st.radio("Output", ["Passages only", "Answer with sources"], horizontal=True)

if st.button("Run", type="primary", disabled=not question.strip() or not active):
    body = {"question": question.strip(), "k": int(k)}
    path = "/retrieve" if output == "Passages only" else "/ask"
    with st.spinner("Working..."):
        result = api("post", path, json=body)
    if result:
        if "answer" in result:
            st.subheader("Answer")
            st.write(result["answer"])
            st.caption(f"Status: **{result['status']}** | Cited IDs: {result['cited_ids']}")
        st.subheader("Evidence")
        for i, p in enumerate(result["passages"]):
            with st.expander(f"[{p['source_id']}] {p['filename']} - page {p['page']}", expanded=(i == 0)):
                st.write(p["excerpt"])
                st.caption(f"Distance: {p['distance']} (lower = closer)")