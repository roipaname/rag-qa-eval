"""LLM-as-judge: is every claim in the answer supported by the retrieved context?"""

import json
import re

from loguru import logger

from src.config import JUDGE_MODEL
from src.generation.generate import get_client

JUDGE_SYSTEM = """You grade the output of a retrieval-augmented question-answering system.

Decide whether every factual claim in the ANSWER is supported by the CONTEXT.
- Supported means stated in, or directly calculable from, the context.
- Do not judge whether the answer is complete; only whether anything in it is unsupported or contradicted.
- A statement that the documents do not cover something counts as supported if the context indeed does not cover it.

Always respond by calling the submit_grade tool."""

GRADE_TOOL = {
    "name": "submit_grade",
    "description": "Submit the faithfulness grade for the answer.",
    "input_schema": {
        "type": "object",
        "properties": {
            "faithful": {
                "type": "boolean",
                "description": "true if every claim is supported by the context",
            },
            "unsupported_claims": {
                "type": "array",
                "items": {"type": "string"},
                "description": "claims not supported by the context; empty if faithful",
            },
            "reason": {
                "type": "string",
                "description": "one sentence explaining the grade",
            },
        },
        "required": ["faithful", "unsupported_claims", "reason"],
    },
}


def judge_faithfulness(question: str, answer: str, chunks: list[dict]) -> dict:
    context = "\n".join(
        f'<document id="{c["id"]}">\n{c["text"]}\n</document>' for c in chunks
    )
    content = (
        f"<context>\n{context}\n</context>\n\n"
        f"<question>{question}</question>\n\n<answer>{answer}</answer>"
    )

    response = get_client().messages.create(
        model=JUDGE_MODEL,
        max_tokens=512,
        system=JUDGE_SYSTEM,
        tools=[GRADE_TOOL],
        tool_choice={"type": "auto"},
        messages=[{"role": "user", "content": content}],
    )

    tool_call = next((b for b in response.content if b.type == "tool_use"), None)
    if tool_call:
        return tool_call.input

    # Fallback: try to find JSON in a plain-text reply
    text = "".join(b.text for b in response.content if b.type == "text")
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    logger.warning("Judge returned no usable grade")
    return {
        "faithful": None,
        "unsupported_claims": [],
        "reason": "judge returned no grade",
    }
