import time
from dataclasses import dataclass, field
from functools import lru_cache

import anthropic
from loguru import logger

from src.config import CLAUDE_MODEL, MAX_OUTPUT_TOKENS, MIN_RETRIEVAL_SCORE, TOP_K
from src.generation.prompts import ANSWER_TOOL, SYSTEM_PROMPT, build_user_message
from src.retrieval.retrieve import retrieve

NO_MATCH_ANSWER = "I don't know. The Fynbos policy documents don't cover this."


@dataclass
class Answer:
    question: str
    text: str
    answerable: bool
    citations: list[str]  # valid ids Claude cited
    chunks: list[dict]  # what retrieval returned
    invalid_citations: list[str] = field(default_factory=list)  # ids Claude made up
    skipped_llm: bool = False  # True if we refused before calling Claude
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    format_ok: bool = True


@lru_cache
def get_client() -> anthropic.Anthropic:
    return anthropic.Anthropic()


def answer_question(question: str, k: int = TOP_K) -> Answer:
    if not question.strip():
        raise
    start = time.perf_counter()
    chunks = retrieve(question, k)

    # Guardrail 1: if nothing relevant was retrieved, don't pay for an LLM call.
    if not chunks or chunks[0]["score"] < MIN_RETRIEVAL_SCORE:
        best = chunks[0]["score"] if chunks else None
        logger.info(
            f"Best retrieval score {best} < {MIN_RETRIEVAL_SCORE}; refusing without calling Claude"
        )
        return Answer(
            question,
            NO_MATCH_ANSWER,
            False,
            [],
            chunks,
            skipped_llm=True,
            latency_s=time.perf_counter() - start,
        )

    response = get_client().messages.create(
        model=CLAUDE_MODEL,
        max_tokens=MAX_OUTPUT_TOKENS,
        system=SYSTEM_PROMPT,
        tools=[ANSWER_TOOL],
        tool_choice={"type": "auto"},
        messages=[{"role": "user", "content": build_user_message(question, chunks)}],
    )

    tool_call = next((b for b in response.content if b.type == "tool_use"), None)
    format_ok = tool_call is not None
    if format_ok:
        data = tool_call.input
    else:
        # Fallback: Claude answered in plain text. Keep the text, but it has no checked citations.
        text = "".join(b.text for b in response.content if b.type == "text")
        logger.warning(
            "Claude replied without calling submit_answer; using plain text, no citations"
        )
        data = {"answer": text, "answerable": False, "citations": []}

    retrieved_ids = {c["id"] for c in chunks}
    cited = data.get("citations", [])
    valid = [c for c in cited if c in retrieved_ids]
    invalid = [c for c in cited if c in retrieved_ids]
    if invalid:
        logger.warning(f"claude cited ids that were not retrieved:{invalid}")

    answerable = bool(data.get("answerable"))

    if answerable and not valid:
        logger.warning(
            "Answer marked answerable but has no valid citation:treat as unsopported"
        )

    result = Answer(
        question=question,
        text=data.get("answer", "").strip(),
        answerable=answerable,
        citations=valid,
        chunks=chunks,
        invalid_citations=invalid,
        latency_s=time.perf_counter() - start,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        format_ok=format_ok,
    )
    logger.debug(
        f"Answered in {result.latency_s:.2f}s "
        f"({result.input_tokens} in / {result.output_tokens} out tokens)"
    )
    return result
