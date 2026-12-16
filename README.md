# AI Document Assistant

Ask questions about your own documents. The app splits files into passages, indexes them with FAISS, retrieves the passages closest to your question, and has an LLM answer using only those passages. Every answer shows the sources it used.

## How it works

1. **Load**: `rag/loader.py` reads PDF (page by page), TXT and MD files.
2. **Chunk**: `rag/store.py` splits text into 800-character overlapping passages.
3. **Embed and index**: passages are turned into vectors with a local sentence-transformers model and stored in FAISS.
4. **Retrieve**: the question is embedded and the top-k nearest passages are fetched.
5. **Answer**: `rag/qa.py` sends the passages and question to the LLM with an instruction to answer only from them and cite `[1]`, `[2]`.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # then add your API key
streamlit run app.py
```

Upload files in the sidebar, click **Build index**, then ask questions. Try `sample_docs/refund_policy.txt`.

Command line:

```bash
python cli.py ingest sample_docs/refund_policy.txt
python cli.py ask "How long do I have to request a refund?"
```

## Choosing the LLM

Set `LLM_PROVIDER` in `.env` to `anthropic`, `openai` or `ollama` (free, runs locally; install Ollama and run `ollama pull llama3.1`). Install the matching package from `requirements.txt` and set `LLM_MODEL` to override the default model.

## Tests

```bash
pip install -r requirements-dev.txt
EMBEDDINGS=hash pytest
```

The tests use offline keyword embeddings and a fake LLM, so they need no API key or downloads.

## Limitations

- Scanned PDFs have no text layer and need OCR first.
- Each upload builds a fresh in-memory index. `cli.py` saves one to `./index`.
- Answers are only as good as retrieval; raise "Passages to retrieve" for broader questions.

## Ideas to extend

Add a reranker, support DOCX, keep chat history in the prompt, or swap FAISS for ChromaDB.
# AI-DOCUMENT-ASSISTENT
