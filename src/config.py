import os
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

# ==========================================
# PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

ENV_FILE = ROOT / ".env"
load_dotenv(ENV_FILE)

DATA_DIR = ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_EVAL_DIR = DATA_DIR / "eval"

CHROMA_DIR = ROOT / "chroma_db"
LOG_DIR = ROOT / "logs"

# Create directories automatically
for directory in [DATA_DIR, DATA_RAW_DIR, DATA_EVAL_DIR, CHROMA_DIR, LOG_DIR]:
    directory.mkdir(exist_ok=True, parents=True)


# ==========================================
# LOGGING
# ==========================================

logger.remove()

logger.add(
    sink=lambda message: print(message, end=""),
    level=os.getenv("LOG_LEVEL", "INFO"),
    colorize=True,
)

logger.add(
    LOG_DIR / "app.log",
    rotation="10 MB",
    retention="7 days",
    compression="zip",
    level="DEBUG",
)


# ==========================================
# VECTOR DATABASE
# ==========================================

COLLECTION = os.getenv("CHROMA_COLLECTION", "policy_docs")


# ==========================================
# EMBEDDINGS
# ==========================================

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


# ==========================================
# TEXT CHUNKING
# ==========================================

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "180"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "40"))

if CHUNK_SIZE <= 0:
    raise ValueError("CHUNK_SIZE must be greater than 0")

if CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError("CHUNK_OVERLAP must be >= 0 and < CHUNK_SIZE")


# ==========================================
# RETRIEVAL
# ==========================================

TOP_K = int(os.getenv("TOP_K", "4"))


# ==========================================
# VALIDATION
# ==========================================

if not EMBED_MODEL:
    raise ValueError("EMBED_MODEL cannot be empty")

logger.info("Configuration loaded successfully")
logger.info(f"Project root: {ROOT}")
logger.info(f"Embedding model: {EMBED_MODEL}")
logger.info(f"ChromaDB directory: {CHROMA_DIR}")
