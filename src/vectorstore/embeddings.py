"""Turn text into vectors with all-MiniLM-L6-v2, run through ONNX (no PyTorch needed)."""

from functools import lru_cache
from pathlib import Path

from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from loguru import logger
from tokenizers import Tokenizer

MAX_TOKENS = 256  # all-MiniLM-L6-v2 reads at most 256 tokens; the rest is cut off


@lru_cache
def get_model() -> ONNXMiniLM_L6_V2:
    logger.info("Loading embedding model: all-MiniLM-L6-v2 (ONNX)")
    model = ONNXMiniLM_L6_V2()
    model(["warm-up"])  # downloads the model (~80 MB) on first run
    return model


def embed(texts: list[str]) -> list[list[float]]:
    vectors = get_model()(texts)  # already L2-normalised
    return [v.tolist() for v in vectors]


@lru_cache
def _raw_tokenizer() -> Tokenizer:
    """Same tokenizer as the model, but without truncation, so we can measure real length."""
    model = get_model()
    path = Path(model.DOWNLOAD_PATH) / model.EXTRACTED_FOLDER_NAME / "tokenizer.json"
    tok = Tokenizer.from_file(str(path))
    tok.no_truncation()
    tok.no_padding()
    return tok


def count_truncated(texts: list[str]) -> int:
    """How many chunks are longer than the model can read."""
    tok = _raw_tokenizer()
    return sum(len(tok.encode(t).ids) > MAX_TOKENS for t in texts)
