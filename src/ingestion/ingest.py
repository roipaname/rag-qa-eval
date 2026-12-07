from pathlib import Path

from loguru import logger

from src.config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_RAW_DIR
from src.ingestion.chunking import chunk_text
from src.ingestion.loaders import load_documents
from src.vectorstore.embeddings import count_truncated, embed
from src.vectorstore.store import get_collection

BATCH_SIZE = 1000


def main():
    docs = load_documents(DATA_RAW_DIR)
    if not docs:
        raise SystemExit(f"No supported files found in {DATA_RAW_DIR}")

    ids, texts, metas = [], [], []

    for doc in docs:
        stem = Path(doc.source).stem
        for i, chunk in enumerate(chunk_text(doc.text)):
            ids.append(f"{stem}::{i}")
            texts.append(chunk)
            metas.append({"source": doc.source, "chunk": i, **doc.metadata})

    truncated = count_truncated(texts)
    if truncated:
        logger.warning(
            f"{truncated}/{len(texts)} chunks exceed the embedding model's "
            f"token limit and will be cut off; lower CHUNK_SIZE"
        )

    collection = get_collection(reset=True)
    vectors = embed(texts=texts)

    for start in range(0, len(ids), BATCH_SIZE):
        end = start + BATCH_SIZE
        collection.add(
            ids=ids[start:end],
            documents=texts[start:end],
            embeddings=vectors[start:end],
            metadatas=metas[start:end],
        )
    logger.success(
        f"Ingested {len(docs)} docs → {len(ids)} chunks "
        f"(size={CHUNK_SIZE} words, overlap={CHUNK_OVERLAP})"
    )


if __name__ == "__main__":
    main()
