import csv
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from loguru import logger
from pypdf import PdfReader


@dataclass
class Document:
    source: str
    text: str
    metadata: dict = field(default_factory=dict)


def _read_text(path: Path | str) -> str:
    if isinstance(path, str):
        path = Path(path)

    return path.read_text(encoding="utf-8", errors="replace")


def _read_pdf(path: Path | str) -> str:
    if isinstance(path, str):
        path = Path(path)
    reader = PdfReader(path)
    pages: list[str] = [page.extract_text() or "" for page in reader.pages]
    if not any(p.strip() for p in pages):
        logger.warning(f"{path.name}: no extractable text (scanned PDF? needs OCR)")
    return "\n\n".join(pages)


def _read_docx(path: Path) -> str:
    doc = DocxDocument(path)
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    # python-docx skips tables in .paragraphs, so read them separately
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            parts.append(" | ".join(cells))
    return "\n".join(parts)


def _read_html(path: Path) -> str:
    soup = BeautifulSoup(_read_text(path), "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    return soup.get_text(separator="\n")


def _read_csv(path: Path) -> str:
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        return "\n".join(" | ".join(row) for row in csv.reader(f))


READERS = {
    ".txt": _read_text,
    ".md": _read_text,
    ".docx": _read_docx,
    "html": _read_html,
    ".pdf": _read_pdf,
    ".csv": _read_csv,
}


def load_documents(folder: Path) -> list[Document]:
    docs: list[Document] = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        ext = path.suffix.lower()
        reader = READERS.get(ext)
        if reader is None:
            logger.warning(f"Unsupported file type: {path.name}")
            continue
        try:
            text: str = reader(path)
        except Exception as e:
            logger.error(f"Failed to read {path.name}:{e}")
            continue
        if not text.strip():
            logger.warning(f"{path.name}: empty after extraction, skipped")
            continue

        docs.append(
            Document(
                source=path.name,
                text=text,
                metadata={"file_type": path.suffix.lower().lstrip(".")},
            )
        )
        logger.debug(f"Loaded {path.name} ({len(text.split())} words)")

    logger.info(f"Loaded {len(docs)} documents from {folder}")
    return docs
