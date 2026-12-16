"""Command line: python cli.py ingest docs/*.pdf  |  python cli.py ask "your question" """
import argparse

from dotenv import load_dotenv

from rag.embeddings import get_embeddings
from rag.llm import get_llm
from rag.loader import load_file
from rag.qa import answer_question
from rag.store import build_index, load_index, save_index

INDEX_DIR = "index"


def main():
    load_dotenv()
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    ing = sub.add_parser("ingest")
    ing.add_argument("files", nargs="+")
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("-k", type=int, default=4)
    a = p.parse_args()

    emb = get_embeddings()
    if a.cmd == "ingest":
        docs = [d for f in a.files for d in load_file(f)]
        save_index(build_index(docs, emb), INDEX_DIR)
        print(f"Indexed {len(a.files)} file(s) into ./{INDEX_DIR}")
    else:
        result = answer_question(a.question, load_index(INDEX_DIR, emb), get_llm(), a.k)
        print(result.text, "\n")
        for s in result.sources:
            print(f"[{s.number}] {s.file}, page {s.page}")


if __name__ == "__main__":
    main()
