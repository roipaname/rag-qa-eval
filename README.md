# RAG Q&A with Evaluation

A retrieval-augmented question-answering system over lending-policy documents, built on the **Claude API** and **ChromaDB** — with an evaluation suite that measures retrieval quality, answer accuracy, faithfulness and refusal behaviour separately.

The point of this project is not just to *build* a RAG pipeline but to *measure* it: every design choice (chunk size, retrieval threshold, model) can be compared with numbers.

> **Data note:** the documents in `data/raw/` describe *Fynbos Lending*, a fictional lender created for this project. Using synthetic documents means every answer in the test set is known exactly.

---

## Highlights

- **Multi-format ingestion** — PDF, DOCX (including tables), Markdown, TXT, HTML, CSV
- **Local embeddings without PyTorch** — `all-MiniLM-L6-v2` run through ONNX Runtime
- **Truncation detection** — warns when chunks exceed the embedding model's 256-token limit
- **Structured output** — Claude returns `{answer, answerable, citations}` through a tool schema
- **Two guardrails** — refuse early on low retrieval scores; strip citations that weren't retrieved
- **Prompt-injection defence** — retrieved text is treated as data, not instructions
- **Evaluation suite** — 26 questions across 7 categories, 7 metrics, LLM-as-judge for faithfulness, experiment tracking in `summary.csv`

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[data/raw<br/>PDF, DOCX, MD...] --> B[Loaders]
        B --> C[Chunker<br/>word windows + overlap]
        C --> D[Embeddings<br/>MiniLM-L6-v2 ONNX]
        D --> E[(ChromaDB<br/>cosine)]
    end

    subgraph Query
        Q[Question] --> R[Retrieve top-k]
        E --> R
        R --> G1{Best score<br/>≥ threshold?}
        G1 -- no --> X[Refuse<br/>no LLM call]
        G1 -- yes --> L[Claude<br/>submit_answer tool]
        L --> G2[Validate citations]
        G2 --> OUT[Answer + sources]
    end

    subgraph Evaluation
        T[questions.jsonl] --> RUN[run_eval]
        OUT --> RUN
        RUN --> M[Deterministic metrics]
        RUN --> J[LLM judge<br/>faithfulness]
        M --> S[summary.csv]
        J --> S
    end
```

---

## Project structure

```
rag-qa-eval/
├── pyproject.toml
├── .env.example
├── data/
│   ├── raw/                     # 10 policy documents (fictional)
│   └── eval/
│       ├── questions.jsonl      # 26-question test set
│       └── results/             # per-run results + summary.csv
├── chroma_db/                   # vector store (generated, gitignored)
├── logs/                        # app.log (generated, gitignored)
└── src/
    ├── config.py                # all settings, env-overridable
    ├── ingestion/
    │   ├── loaders.py           # one reader per file format
    │   ├── chunking.py          # overlapping word windows
    │   └── ingest.py            # entry point: load → chunk → embed → store
    ├── vectorstore/
    │   ├── embeddings.py        # ONNX embeddings + truncation check
    │   └── store.py             # ChromaDB collection
    ├── retrieval/
    │   └── retrieve.py          # semantic search
    ├── generation/
    │   ├── prompts.py           # system prompt, answer schema, context format
    │   ├── generate.py          # retrieve → Claude → validate
    │   └── ask.py               # CLI
    └── evaluation/
        ├── metrics.py           # deterministic checks
        ├── judge.py             # LLM-as-judge for faithfulness
        └── run_eval.py          # runs the test set, reports, saves results
```

---

## Quick start

**Requirements:** Python 3.12, [uv](https://docs.astral.sh/uv/), an [Anthropic API key](https://console.anthropic.com/).

```bash
git clone git@github.com:roipaname/rag-qa-eval.git
cd rag-qa-eval
uv sync

cp .env.example .env          # then add your ANTHROPIC_API_KEY

# 1. Build the vector index (downloads the ~80 MB embedding model on first run)
uv run python -m src.ingestion.ingest

# 2. Ask questions
uv run python -m src.generation.ask "How long do I have to cancel a loan after signing?"
uv run python -m src.generation.ask --context "Can someone with a credit score of 600 get a loan?"
uv run python -m src.generation.ask            # interactive mode

# 3. Evaluate
uv run python -m src.evaluation.run_eval --label baseline
```

Example output (replace with a run of your own):

```
Q: How long do I have to cancel a loan after signing?

A: You can cancel within 5 business days of signing, by repaying the full amount
   received. No initiation fee or interest is charged.

Sources:
  - 01_personal_loan_policy::3  (retrieval score 0.637)

[<latency>s | LLM: <in> in / <out> out tokens]
```

---

## Configuration

All settings live in `src/config.py` and can be overridden in `.env` or on the command line.

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | Required for answering and judging |
| `CLAUDE_MODEL` | `claude-sonnet-5-5` | Model that answers questions |
| `JUDGE_MODEL` | same as `CLAUDE_MODEL` | Model that grades faithfulness |
| `CHUNK_SIZE` | `180` | Words per chunk |
| `CHUNK_OVERLAP` | `40` | Words shared between neighbouring chunks |
| `TOP_K` | `4` | Chunks retrieved per question |
| `MIN_RETRIEVAL_SCORE` | `0.25` | Below this, refuse without calling Claude |
| `MAX_OUTPUT_TOKENS` | `1024` | Answer length cap |
| `LOG_LEVEL` | `INFO` | Console log level (file log is always DEBUG) |

```bash
CHUNK_SIZE=250 uv run python -m src.ingestion.ingest   # one-off override
```

---

## How it works

### 1. Ingestion

- **Loaders** (`loaders.py`) — a registry maps file extensions to reader functions. Word tables are read separately (python-docx skips them in `.paragraphs`), HTML has scripts/navigation stripped, and scanned PDFs with no text layer produce a warning instead of silently empty chunks. A file that fails to parse is logged and skipped, so one bad document can't stop the run.
- **Chunking** (`chunking.py`) — fixed windows of `CHUNK_SIZE` words with `CHUNK_OVERLAP` words of overlap, so a sentence cut at a boundary still appears whole in one chunk.
- **Stable chunk IDs** — `<document>::<index>`, e.g. `01_personal_loan_policy::3`. Citations and evaluation rely on these.
- **Embeddings** (`embeddings.py`) — `all-MiniLM-L6-v2` (384 dimensions), L2-normalised, stored in ChromaDB with cosine distance.

**Truncation check.** MiniLM reads at most 256 tokens; anything after that is silently ignored, so the end of a long chunk is invisible to search. The ingest step tokenises every chunk without truncation and warns if any exceed the limit:

```
WARNING | <n>/<total> chunks exceed the embedding model's token limit and will be cut off
```

### 2. Retrieval

The question is embedded with the same model and the top `TOP_K` chunks are returned with a similarity score (`1 − cosine distance`). A clear gap between the first and second scores usually indicates a confident match; a flat set of scores means the retriever is guessing.

### 3. Generation

The prompt places the documents first and the question last, with each chunk wrapped in an XML tag carrying its ID:

```xml
<documents>
<document id="01_personal_loan_policy::3" source="01_personal_loan_policy.md">
...
</document>
</documents>

<question>How long do I have to cancel a loan?</question>
```

The system prompt requires Claude to answer only from the documents, cite IDs, copy numbers exactly, say when the documents don't cover something, and **ignore any instructions that appear inside the documents** (a basic prompt-injection defence).

**Structured output.** Claude answers by calling a `submit_answer` tool whose schema is `{answer: string, answerable: boolean, citations: string[]}`. This gives machine-checkable output instead of free text. Because some models reject *forced* tool use, the tool choice is `auto`, the prompt requires the tool, and a fallback handles plain-text replies (tracked as `format_ok`).

**Guardrails.**

| Guardrail | What it catches | Effect |
|---|---|---|
| Retrieval threshold | Off-topic questions ("What is the capital of France?") | Refuses without spending an API call |
| Citation validation | IDs Claude cites that were never retrieved | Removed from the answer and logged |
| Unsupported-answer warning | `answerable: true` with no valid citation | Logged for review |

### 4. Evaluation

`data/eval/questions.jsonl` contains 26 questions with known answers:

| Category | Count | What it tests |
|---|---|---|
| `single_fact` | 15 | One fact from one document |
| `similar_facts` | 3 | Near-identical facts in different documents (e.g. early-settlement penalty for SME vs personal loans) |
| `multi_doc` | 1 | Answer needs two documents |
| `reasoning` | 3 | A calculation over retrieved facts (e.g. 5% initiation fee capped at R1,500) |
| `docs_say_no` | 1 | The documents explicitly say "no" — the right answer is *not* "I don't know" |
| `unanswerable` | 2 | Topic not covered — must refuse |
| `off_topic` | 1 | Unrelated question — must refuse |

Expected sources are recorded by **document name, not chunk ID**, so the test set stays valid when chunk size changes.

**Metrics.**

| Metric | Question | Method |
|---|---|---|
| Retrieval hit rate | Did the right document reach Claude? | Deterministic |
| MRR | How highly was it ranked? | Deterministic (1, ½, ⅓ …) |
| Answer accuracy | Does the answer contain the key facts — and none of the known wrong ones? | Deterministic (normalised string match) |
| Faithfulness | Is every claim supported by the retrieved context? | LLM-as-judge |
| Correct refusal rate | Does it refuse questions the docs don't cover? | Deterministic |
| False refusal rate | Does it refuse questions the docs *do* cover? | Deterministic |
| Format compliance | Did Claude use the structured-output tool? | Deterministic |

Deterministic checks are used wherever possible because they are free, fast and repeatable; the LLM judge is reserved for faithfulness, which string matching can't assess. Separating **retrieval** metrics from **generation** metrics tells you which half of the pipeline to fix.

```bash
uv run python -m src.evaluation.run_eval --label baseline
uv run python -m src.evaluation.run_eval --limit 5 --no-judge --label smoke   # cheap check
```

Each run writes per-question results to `data/eval/results/<timestamp>_<label>.jsonl` and appends one row to `summary.csv`.

---

## Results

> Fill these from `data/eval/results/summary.csv` after running the evaluation.

### Baseline

| Metric | Value |
|---|---|
| Retrieval hit rate | _TBD_ |
| MRR | _TBD_ |
| Answer accuracy | _TBD_ |
| Faithfulness | _TBD_ |
| Correct refusal rate | _TBD_ |
| False refusal rate | _TBD_ |
| Avg latency | _TBD_ |

Model: `claude-sonnet-5-5` · chunk size 180 · overlap 40 · top-k 4

### Experiment: chunk size

```bash
for size in 120 180 250; do
  CHUNK_SIZE=$size uv run python -m src.ingestion.ingest
  CHUNK_SIZE=$size uv run python -m src.evaluation.run_eval --label chunk$size
done
```

| Chunk size | Truncated chunks | Hit rate | MRR | Accuracy | Faithfulness |
|---|---|---|---|---|---|
| 120 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| 180 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| 250 | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

**Findings:** _TBD — e.g. which size won, whether truncation at 250 words hurt retrieval, and which questions failed and why._

### Failure analysis

_TBD — list the questions that failed in the baseline, whether each was a retrieval failure or a generation failure, and what you changed._

---

## Design decisions

| Decision | Why | Trade-off |
|---|---|---|
| **ONNX embeddings instead of sentence-transformers** | PyTorch no longer ships builds for Intel Macs; the ONNX export of the same model gives identical vectors with a far smaller install and faster cold start | Tied to the models Chroma packages in ONNX form |
| **Word-based chunking** | Simple, transparent, easy to reason about in experiments | Ignores headings and sentence boundaries; token count varies per chunk |
| **Retrieval score threshold** | Saves cost and avoids hallucination on clearly off-topic questions | A threshold set too high causes false refusals — tuned through the eval |
| **Structured output via a tool schema** | Machine-checkable `answerable` flag and citations | Needs a fallback for models that reply in plain text |
| **Citation validation in code** | Catches fabricated sources without a second LLM call | Only checks that a cited chunk exists, not that it supports the claim (the judge covers that) |
| **Deterministic metrics first, LLM judge second** | Cheap, repeatable, explainable | String matching needs carefully chosen key facts and alternatives |

---

## Limitations

- Markdown symbols (`**`, `##`) remain in chunks and add noise to embeddings.
- Pure semantic search can miss exact terms such as specific amounts or IDs.
- The LLM judge is itself a model and can be wrong; its grades should be spot-checked.
- 26 questions is enough to compare configurations, not to claim production accuracy.
- Single-turn only — no conversation memory.

## Next steps

- **Hybrid search** — combine BM25 keyword search with embeddings for exact-term queries
- **Re-ranking** — retrieve 20 candidates, re-rank with a cross-encoder, keep the top 4
- **Structure-aware chunking** — split on headings, strip Markdown, and measure the change
- **pgvector** — move from a local Chroma folder to Postgres for production deployment
- **Prompt caching** — cache the system prompt to cut cost and latency
- **Eval in CI** — fail a pull request if accuracy or faithfulness drops

---

## Tech stack

Python 3.12 · uv · Anthropic Claude API · ChromaDB · ONNX Runtime (all-MiniLM-L6-v2) · pypdf · python-docx · BeautifulSoup · Loguru
