from pathlib import Path

from langchain_core.documents import Document

SUPPORTED = {".pdf", ".txt", ".md"}


def load_file(path, name=None):
    """Read a PDF, TXT or MD file into Documents (one per PDF page)."""
    p = Path(path)
    name = name or p.name
    suffix = p.suffix.lower()

    if suffix == ".pdf":
        from pypdf import PdfReader

        docs = []
        for number, page in enumerate(PdfReader(str(p)).pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                docs.append(Document(page_content=text, metadata={"source": name, "page": number}))
        return docs

    if suffix in {".txt", ".md"}:
        text = p.read_text(encoding="utf-8", errors="ignore").strip()
        return [Document(page_content=text, metadata={"source": name, "page": 1})] if text else []

    raise ValueError(f"Unsupported file type '{suffix}'. Use one of: {', '.join(sorted(SUPPORTED))}")
