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

EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2 (ONNX)")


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
# GENERATION (CLAUDE)
# ==========================================

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "1024"))
MIN_RETRIEVAL_SCORE = float(os.getenv("MIN_RETRIEVAL_SCORE", "0.25"))
JUDGE_MODEL = os.getenv("JUDGE_MODEL", CLAUDE_MODEL)
if not ANTHROPIC_API_KEY:
    logger.warning(
        "ANTHROPIC_API_KEY is not set; ingestion works, but answering questions will fail"
    )
# ==========================================
# VALIDATION
# ==========================================

if not EMBED_MODEL:
    raise ValueError("EMBED_MODEL cannot be empty")

logger.info("Configuration loaded successfully")
logger.info(f"Project root: {ROOT}")
logger.info(f"Embedding model: {EMBED_MODEL}")
logger.info(f"ChromaDB directory: {CHROMA_DIR}")
