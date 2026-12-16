from dataclasses import dataclass, field

from .store import retrieve

SYSTEM_PROMPT = (
    "You answer questions using only the numbered context passages provided. "
    "If the answer is not in the context, say you could not find it in the documents. "
    "Cite passages like [1] or [2] after the claims they support. Be concise."
)


@dataclass
class Source:
    number: int
    file: str
    page: int
    text: str
    distance: float


@dataclass
class Answer:
    text: str
    sources: list = field(default_factory=list)


def _as_text(content):
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)


def answer_question(question, store, llm, k=4):
    hits = retrieve(store, question, k)
    sources = [
        Source(i, d.metadata.get("source", "?"), d.metadata.get("page", 1), d.page_content, float(score))
        for i, (d, score) in enumerate(hits, start=1)
    ]
    context = "\n\n".join(f"[{s.number}] ({s.file}, page {s.page})\n{s.text}" for s in sources)
    reply = llm.invoke([("system", SYSTEM_PROMPT), ("human", f"Context:\n{context}\n\nQuestion: {question}")])
    return Answer(_as_text(reply.content).strip(), sources)
