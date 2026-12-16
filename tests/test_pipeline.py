import os

os.environ["EMBEDDINGS"] = "hash"

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from reportlab.pdfgen import canvas

from rag.embeddings import get_embeddings
from rag.loader import load_file
from rag.qa import answer_question
from rag.store import build_index, load_index, save_index


def make_files(tmp_path):
    refund = tmp_path / "refund.txt"
    refund.write_text("Refund policy: customers may request a refund within 30 days of purchase.")
    shipping = tmp_path / "shipping.txt"
    shipping.write_text("Shipping: orders are delivered in 5 to 7 business days by courier.")
    return [refund, shipping]


def test_retrieval_returns_the_right_source(tmp_path):
    docs = [d for f in make_files(tmp_path) for d in load_file(f)]
    store = build_index(docs, get_embeddings())
    llm = FakeListChatModel(responses=["Refunds are allowed within 30 days [1]."])
    result = answer_question("How many days do I have to get a refund?", store, llm, k=2)
    assert result.sources[0].file == "refund.txt"
    assert "30 days" in result.text


def test_pdf_pages_keep_page_numbers(tmp_path):
    pdf = tmp_path / "doc.pdf"
    c = canvas.Canvas(str(pdf))
    c.drawString(72, 750, "Page one talks about apples.")
    c.showPage()
    c.drawString(72, 750, "Page two talks about oranges.")
    c.save()
    docs = load_file(pdf)
    assert [d.metadata["page"] for d in docs] == [1, 2]
    store = build_index(docs, get_embeddings())
    top = answer_question("oranges", store, FakeListChatModel(responses=["ok"]), k=1).sources[0]
    assert top.page == 2


def test_index_can_be_saved_and_reloaded(tmp_path):
    docs = [d for f in make_files(tmp_path) for d in load_file(f)]
    emb = get_embeddings()
    save_index(build_index(docs, emb), str(tmp_path / "idx"))
    store = load_index(str(tmp_path / "idx"), emb)
    llm = FakeListChatModel(responses=["ok"])
    assert answer_question("courier delivery", store, llm, k=1).sources[0].file == "shipping.txt"


def test_unsupported_file_type(tmp_path):
    f = tmp_path / "x.exe"
    f.write_bytes(b"x")
    try:
        load_file(f)
        assert False
    except ValueError as e:
        assert "Unsupported" in str(e)
