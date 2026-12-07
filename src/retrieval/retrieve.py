"""Semantic search over the collection."""

import sys

from src.config import TOP_K
from src.vectorstore.embeddings import embed
from src.vectorstore.store import get_collection


def retrieve(query: str, k: int = TOP_K) -> list[dict]:
    res = get_collection().query(
        query_embeddings=embed([query]),
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    return [
        {"id": id_, "text": doc, "source": meta["source"], "score": round(1 - dist, 3)}
        for id_, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]


if __name__ == "__main__":
    question = (
        " ".join(sys.argv[1:]) or "How long do I have to cancel a loan after signing?"
    )
    print(f"\nQ: {question}\n")
    for hit in retrieve(question):
        print(f"[{hit['score']}] {hit['id']}\n    {hit['text'][:200]}...\n")
