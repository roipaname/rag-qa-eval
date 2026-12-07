"""ChromaDB collection access."""

import chromadb
from loguru import logger

from src.config import CHROMA_DIR, COLLECTION


def get_collection(reset: bool = False):
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    if reset:
        try:
            client.delete_collection(COLLECTION)
            logger.info(f"Deleted existing collection '{COLLECTION}'")
        except Exception:
            pass  # didn't exist yet
    return client.get_or_create_collection(
        COLLECTION, metadata={"hnsw:space": "cosine"}
    )
