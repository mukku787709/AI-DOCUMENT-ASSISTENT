"""Streamlit UI: upload documents, build an index, ask questions."""
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from rag.embeddings import get_embeddings
from rag.llm import get_llm
from rag.loader import SUPPORTED, load_file
from rag.qa import answer_question
from rag.store import build_index

load_dotenv()
st.set_page_config(page_title="AI Document Assistant", page_icon=":page_facing_up:")
st.title("AI Document Assistant")
st.caption("Upload documents, then ask questions. Answers cite the passages they came from.")


@st.cache_resource
def embeddings():
    return get_embeddings()


with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("PDF, TXT or MD", type=[s.strip(".") for s in SUPPORTED], accept_multiple_files=True)
    top_k = st.slider("Passages to retrieve", 2, 8, 4)
    if st.button("Build index", disabled=not files, type="primary"):
        docs = []
        with tempfile.TemporaryDirectory() as tmp:
            for f in files:
                path = Path(tmp) / f.name
                path.write_bytes(f.getvalue())
                docs += load_file(path, f.name)
        try:
            with st.spinner("Indexing..."):
                st.session_state.store = build_index(docs, embeddings())
            st.session_state.messages = []
            st.success(f"Indexed {len(files)} file(s).")
        except ValueError as e:
            st.error(str(e))

st.session_state.setdefault("messages", [])
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["text"])
        for s in m.get("sources", []):
            with st.expander(f"[{s.number}] {s.file}, page {s.page}"):
                st.write(s.text)

if question := st.chat_input("Ask about your documents", disabled="store" not in st.session_state):
    st.session_state.messages.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                result = answer_question(question, st.session_state.store, get_llm(), top_k)
            st.markdown(result.text)
            for s in result.sources:
                with st.expander(f"[{s.number}] {s.file}, page {s.page}"):
                    st.write(s.text)
            st.session_state.messages.append({"role": "assistant", "text": result.text, "sources": result.sources})
        except Exception as e:  # missing API key, model not found, network
            st.error(f"Could not get an answer: {e}")
if "store" not in st.session_state:
    st.info("Upload files in the sidebar and click Build index to start.")
