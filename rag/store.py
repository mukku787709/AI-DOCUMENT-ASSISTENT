from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(docs, chunk_size=800, chunk_overlap=100):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(docs)


def build_index(docs, embeddings, chunk_size=800, chunk_overlap=100):
    chunks = split_documents(docs, chunk_size, chunk_overlap)
    if not chunks:
        raise ValueError("No readable text found. Scanned PDFs need OCR first.")
    return FAISS.from_documents(chunks, embeddings)


def save_index(store, folder):
    store.save_local(folder)


def load_index(folder, embeddings):
    # The pickle is created by this app on your own machine, so loading it is safe.
    return FAISS.load_local(folder, embeddings, allow_dangerous_deserialization=True)


def retrieve(store, question, k=4):
    """Return (Document, distance) pairs. Lower distance means a closer match."""
    return store.similarity_search_with_score(question, k=k)
