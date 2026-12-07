"""Turn text into vectors with a sentence-transformers model."""

from functools import lru_cache

from loguru import logger
from sentence_transformers import SentenceTransformer

from src.config import EMBED_MODEL


@lru_cache
def get_model() -> SentenceTransformer:
    logger.info(f"Loading embedding model: {EMBED_MODEL}")
    return SentenceTransformer(EMBED_MODEL)


def embed(texts: list[str]) -> list[list[float]]:
    vectors = get_model().encode(
        texts, normalize_embeddings=True, show_progress_bar=len(texts) > 32
    )
    return vectors.tolist()


def count_truncated(texts: list[str]) -> int:
    """How many chunks are longer than the model can read (the rest is silently cut off)."""
    model = get_model()
    return sum(len(model.tokenizer.encode(t)) > model.max_seq_length for t in texts)
