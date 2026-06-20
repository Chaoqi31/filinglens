# FilingLens 🔎📑

**Multimodal RAG over SEC 10-K/10-Q filings, evaluated against XBRL ground truth.**

Ask natural-language questions across **101 S&P 100 companies** (2,015 filings, ~171M tokens) and
get grounded, cited answers — with *measured* evidence that each retrieval technique helps.

[![demo](https://img.shields.io/badge/demo-streamlit-ff4b4b)](#quickstart) · [![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

---

## Results

XBRL exact-match eval (n=80), auto-generated from SEC `companyfacts` ground truth:

| metric | dense baseline | **integrated system** | change |
|---|---|---|---|
| answer accuracy (overall) | 0.09 | **0.74** | **8×** |
| recall@5 | 0.39 | **0.77** | +97% |
| MRR | 0.34 | **0.84** | +147% |

By question type (integrated): **lookup 0.61 · multi-hop growth 0.00→0.79 · cross-company compare 0.03→0.84**.

Full ablation: [eval_results/ablation.md](eval_results/ablation.md).

## Why it's hard

100-page filings are long, table-dense, and numeric. Naive RAG fails where analysts care most:
plain-text extraction *loses* financial-statement numbers (e.g. BNY's net income appeared in
**0 of 9,065** text chunks), and dense retrieval buries the one line item that matters under prose.

## What moved the needle

1. **Hybrid retrieval** — BGE-M3 dense + sparse fused with Reciprocal Rank Fusion.
2. **Entity filter** — extract the company from the query, scope retrieval to it (recall@5 0.39→0.60).
3. **Single-period financial chunks** — index each statement per fiscal year with full-dollar
   values from the filing's inline XBRL (fixes wrong-column extraction → lookup 0.20→0.61).
4. **Query decomposition** — split multi-hop questions into atomic sub-queries, answer each,
   then synthesize (growth 0→0.79, compare 0.03→0.84).
5. **Cross-encoder reranking** + **scale-aware numeric scoring** (filings report in thousands/millions).
6. **Structured routing** — for an exact figure, route to the structured XBRL source instead of vector
   RAG; validated on the independent FinanceBench benchmark (0.15 → 0.22, see
   [the ablation](eval_results/ablation.md)).

## Architecture

```mermaid
flowchart LR
    Q[Question] --> EX[entity extract + decompose]
    EX --> EMB[BGE-M3 embed]
    EMB --> QD[(Qdrant: dense+sparse<br/>646k chunks)]
    QD --> RRF[RRF + company filter + rerank]
    RRF --> GEN[DeepSeek-V4 + citations]
    GEN --> A[Grounded answer]
    subgraph Offline indexing
      SEC[SEC EDGAR<br/>10-K/10-Q + XBRL] --> CH[section-aware chunks<br/>+ single-period financials]
      CH --> MOD[Modal A10G embed] --> QD
      SEC --> EV[XBRL companyfacts<br/>-> exact-match eval set]
    end
```

_Full system (indexing · serving · eval · observability):_ [docs/architecture.svg](docs/architecture.svg).

- **Retrieval:** self-hosted BGE-M3 (dense+sparse) on Qdrant; bulk embedding on Modal serverless
  GPU (indexed 646k chunks for ~$2). **Generation:** DeepSeek-V4-Flash (Anthropic-compatible
  endpoint), with enforced citations. **Eval:** XBRL `companyfacts` → auto exact-match QA.

## Quickstart

```bash
uv sync --extra ml --extra eval                       # deps
cp .env.example .env                                  # set SEC_USER_AGENT, DEEPSEEK_API_KEY
docker run -d -p 6333:6333 qdrant/qdrant              # vector DB
uv run filinglens ingest universe && uv run filinglens ingest facts
uv run filinglens ingest filings --years 5 && uv run filinglens ingest chunk
uv run filinglens index build --modal                 # embed + index (GPU)
uv run streamlit run serving/streamlit_app.py         # local demo
```

Evaluate: `uv run filinglens eval questions && uv run filinglens eval run --variant decompose`
(variants: `dense|hybrid|rerank|filter|filter_rerank|hyde|crag|decompose|router`). Generation
quality + external benchmark: `uv run filinglens eval ragas` · `uv run filinglens eval financebench`.

## Stack

BGE-M3 · Qdrant (hybrid RRF + multivector-ready) · BGE-reranker-v2-m3 · query decomposition ·
structured XBRL routing · LangGraph CRAG · HyDE · DeepSeek-V4 · Modal · FastAPI · Next.js ·
RAGAS · FinanceBench · Arize Phoenix · edgartools · Streamlit · Typer.

## License

MIT
