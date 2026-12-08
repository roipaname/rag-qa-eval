"""Run the evaluation set and report metrics.

    uv run python -m src.evaluation.run_eval --label baseline
    uv run python -m src.evaluation.run_eval --limit 5 --no-judge     # quick, cheap check

Per-question results → data/eval/results/<timestamp>_<label>.jsonl
One summary row per run → data/eval/results/summary.csv (for comparing experiments)
"""

import argparse
import csv
import json
from datetime import datetime

from loguru import logger

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CLAUDE_MODEL,
    DATA_EVAL_DIR,
    MIN_RETRIEVAL_SCORE,
    TOP_K,
)
from src.evaluation.judge import judge_faithfulness
from src.evaluation.metrics import (
    check_key_facts,
    mean,
    reciprocal_rank,
    retrieval_hit,
    source_stem,
)
from src.generation.generate import answer_question

QUESTIONS_FILE = DATA_EVAL_DIR / "questions.jsonl"
RESULTS_DIR = DATA_EVAL_DIR / "results"


def load_questions(limit: int | None = None) -> list[dict]:
    lines = [l for l in QUESTIONS_FILE.read_text().splitlines() if l.strip()]
    questions = [json.loads(l) for l in lines]
    return questions[:limit] if limit else questions


def evaluate_one(q: dict, use_judge: bool) -> dict:
    a = answer_question(q["question"])
    retrieved = [source_stem(c["source"]) for c in a.chunks]

    row = {
        "id": q["id"],
        "category": q["category"],
        "question": q["question"],
        "expected_answerable": q["answerable"],
        "answerable": a.answerable,
        "answer": a.text,
        "citations": a.citations,
        "retrieved": retrieved,
        "skipped_llm": a.skipped_llm,
        "format_ok": a.format_ok,
        "invalid_citations": a.invalid_citations,
        "latency_s": round(a.latency_s, 2),
        "input_tokens": a.input_tokens,
        "output_tokens": a.output_tokens,
    }

    if q["answerable"]:
        row["retrieval_hit"] = retrieval_hit(
            retrieved, q["expected_sources"], q.get("source_match", "any")
        )
        row["reciprocal_rank"] = reciprocal_rank(retrieved, q["expected_sources"])
        facts_ok, missing, forbidden = check_key_facts(
            a.text, q["key_facts"], q.get("must_not_contain", [])
        )
        row["correct"] = a.answerable and facts_ok
        row["false_refusal"] = not a.answerable
        row["missing_facts"], row["forbidden_found"] = missing, forbidden
    else:
        row["correct"] = not a.answerable
        row["correct_refusal"] = not a.answerable

    # Faithfulness only makes sense when Claude actually produced an answer
    if use_judge and a.answerable and not a.skipped_llm:
        grade = judge_faithfulness(q["question"], a.text, a.chunks)
        row["faithful"] = grade.get("faithful")
        row["unsupported_claims"] = grade.get("unsupported_claims", [])
        row["judge_reason"] = grade.get("reason", "")

    return row


def summarise(rows: list[dict], label: str) -> dict:
    ans = [r for r in rows if r.get("expected_answerable")]
    unans = [r for r in rows if not r.get("expected_answerable")]
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "label": label,
        "model": CLAUDE_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "top_k": TOP_K,
        "min_score": MIN_RETRIEVAL_SCORE,
        "n": len(rows),
        "errors": sum("error" in r for r in rows),
        "retrieval_hit_rate": mean(r.get("retrieval_hit") for r in ans),
        "mrr": mean(r.get("reciprocal_rank") for r in ans),
        "answer_accuracy": mean(r.get("correct") for r in rows if "error" not in r),
        "faithfulness": mean(r.get("faithful") for r in rows),
        "correct_refusal_rate": mean(r.get("correct_refusal") for r in unans),
        "false_refusal_rate": mean(r.get("false_refusal") for r in ans),
        "format_ok_rate": mean(r.get("format_ok") for r in rows),
        "avg_latency_s": mean(r.get("latency_s") for r in rows),
        "total_input_tokens": sum(r.get("input_tokens", 0) for r in rows),
        "total_output_tokens": sum(r.get("output_tokens", 0) for r in rows),
    }


def print_report(summary: dict, rows: list[dict]) -> None:
    print("\n" + "=" * 60)
    print(
        f" EVAL: {summary['label']}  ({summary['n']} questions, model {summary['model']})"
    )
    print("=" * 60)
    for key in [
        "retrieval_hit_rate",
        "mrr",
        "answer_accuracy",
        "faithfulness",
        "correct_refusal_rate",
        "false_refusal_rate",
        "format_ok_rate",
        "avg_latency_s",
    ]:
        print(f"  {key:<22} {summary[key]}")
    print(
        f"  {'tokens (in / out)':<22} {summary['total_input_tokens']} / {summary['total_output_tokens']}"
    )

    failures = [
        r
        for r in rows
        if "error" in r
        or not r.get("correct")
        or r.get("faithful") is False
        or r.get("retrieval_hit") is False
    ]
    if failures:
        print(f"\n FAILURES ({len(failures)})")
        for r in failures:
            problems = []
            if "error" in r:
                problems.append(f"error: {r['error']}")
            if r.get("retrieval_hit") is False:
                problems.append(f"retrieval miss (got {sorted(set(r['retrieved']))})")
            if r.get("false_refusal"):
                problems.append("refused but answer was in the docs")
            if r.get("expected_answerable") is False and not r.get("correct"):
                problems.append("answered a question the docs don't cover")
            if r.get("missing_facts"):
                problems.append(f"missing {r['missing_facts']}")
            if r.get("forbidden_found"):
                problems.append(f"wrong fact {r['forbidden_found']}")
            if r.get("faithful") is False:
                problems.append(f"unfaithful: {r.get('unsupported_claims')}")
            print(f"  [{r['id']}] {r['question']}")
            for p in problems:
                print(f"      - {p}")
            if r.get("answer"):
                print(f"      answer: {r['answer'][:150]}")
    print()


def save(rows: list[dict], summary: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    detail_path = RESULTS_DIR / f"{stamp}_{summary['label']}.jsonl"
    with detail_path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    summary_path = RESULTS_DIR / "summary.csv"
    is_new = not summary_path.exists()
    with summary_path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary))
        if is_new:
            writer.writeheader()
        writer.writerow(summary)
    logger.info(f"Saved {detail_path.name} and appended to {summary_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline")
    parser.add_argument(
        "--label", default="run", help="name for this run, e.g. chunk180"
    )
    parser.add_argument("--limit", type=int, help="only run the first N questions")
    parser.add_argument(
        "--no-judge", action="store_true", help="skip the LLM faithfulness judge"
    )
    args = parser.parse_args()

    questions = load_questions(args.limit)
    rows = []
    for i, q in enumerate(questions, start=1):
        logger.info(f"[{i}/{len(questions)}] {q['id']}: {q['question']}")
        try:
            rows.append(evaluate_one(q, use_judge=not args.no_judge))
        except Exception as e:  # keep going; one API hiccup shouldn't kill the run
            logger.error(f"{q['id']} failed: {e}")
            rows.append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "question": q["question"],
                    "expected_answerable": q["answerable"],
                    "error": str(e),
                }
            )

    summary = summarise(rows, args.label)
    print_report(summary, rows)
    save(rows, summary)


if __name__ == "__main__":
    main()
