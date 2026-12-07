"""Command-line Q&A.

One question:   uv run python -m src.generation.ask "Can I cancel my loan?"
Interactive:    uv run python -m src.generation.ask
Show chunks:    add --context
"""

import sys

from src.generation.generate import Answer, answer_question


def print_answer(a: Answer, show_context: bool = False) -> None:
    print(f"\nQ: {a.question}\n")
    print(f"A: {a.text}\n")

    if a.citations:
        print("Sources:")
        scores = {c["id"]: c["score"] for c in a.chunks}
        for cid in a.citations:
            print(f"  - {cid}  (retrieval score {scores[cid]})")
    elif not a.answerable:
        print("(no answer found in the documents)")
    if a.invalid_citations:
        print(f"⚠ Made-up citations removed: {a.invalid_citations}")

    if show_context:
        print("\nRetrieved chunks:")
        for c in a.chunks:
            print(f"  [{c['score']}] {c['id']}\n      {c['text'][:160]}...")

    llm = (
        "skipped (low retrieval score)"
        if a.skipped_llm
        else f"{a.input_tokens} in / {a.output_tokens} out tokens"
    )
    print(f"\n[{a.latency_s:.2f}s | LLM: {llm}]\n")


def main() -> None:
    args = sys.argv[1:]
    show_context = "--context" in args
    args = [x for x in args if x != "--context"]

    if args:
        print_answer(answer_question(" ".join(args)), show_context)
        return

    print("Fynbos policy assistant. Type a question, or 'q' to quit.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question.lower() in {"q", "quit", "exit"}:
            break
        if question:
            print_answer(answer_question(question), show_context)


if __name__ == "__main__":
    main()
