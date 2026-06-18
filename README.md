# FilingLens 🔎📑

**Production-grade multimodal RAG over SEC 10-K/10-Q filings, evaluated against XBRL ground truth.**

> Ask quantitative and qualitative questions across S&P 100 annual/quarterly reports — and see *measured* evidence that each retrieval technique actually helps.

[![Demo](https://img.shields.io/badge/demo-live-brightgreen)](#) · [![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

---

## Why this exists

Financial filings are long (100+ pages), table-dense, and numeric. Naive RAG fails on exactly
the questions analysts care about:

- **Numeric** — *"What was NVDA's R&D expense in FY2024?"* — fixed-size chunks shred tables and
  dense vectors miss exact figures.
- **Tabular / visual** — financial statements are 2-D; text chunking and OCR mangle multi-line
  tables and footnotes.

FilingLens layers mainstream RAG techniques to fix this, and — crucially — **proves the gains
with hard metrics**. SEC's XBRL `companyfacts` API gives structured ground-truth numbers, so the
numeric eval is *exact-match accuracy*, not a fuzzy LLM score.

## What's inside

| Capability | Technique |
|---|---|
| Section-aware + parent-child chunking | preserves 10-K Item boundaries |
| Contextual Retrieval | Anthropic chunk-context prefixes (−49% retrieval failure) |
| Hybrid search | BGE-M3 dense + sparse → Reciprocal Rank Fusion |
| Reranking | BGE-reranker-v2-m3 cross-encoder |
| Query transforms | decomposition (multi-hop compare) + HyDE |
| Multimodal retrieval | ColQwen2.5 visual late-interaction on table/chart pages |
| Agentic self-correction | LangGraph CRAG (retrieval grading → rewrite/abstain) |
| Grounded generation | Claude Sonnet 4.6 with enforced citations |

## Evaluation (the point)

- **XBRL exact-match numeric set** — auto-generated from `companyfacts` (ground truth).
- **FinanceBench** — public benchmark (10,231 Q / 360 docs) for comparability.
- **Metrics** — retrieval `recall@k / MRR / nDCG@10`; answer `exact-match`; generation
  `RAGAS faithfulness / answer-relevancy / context precision+recall`.
- **Ablation table** — every technique layer reported with its metric lift.

> 📊 Results table and architecture diagram land here as the build progresses.

## Architecture

Next.js (Vercel) → Modal FastAPI (scale-to-zero, GPU embedders + CRAG) → Qdrant
(dense + sparse + ColQwen multivector) + Claude API. Observability via Arize Phoenix.

See [docs/](docs/) for the full diagram.

## Quickstart

```bash
uv sync                                  # base deps
cp .env.example .env                     # add SEC_USER_AGENT + ANTHROPIC_API_KEY
uv run filinglens ingest universe        # resolve S&P 100 -> CIK
uv run filinglens ingest facts           # cache XBRL ground truth
# … filings download, indexing, eval — see docs/
```

## Status

🚧 Under active construction. Build phases tracked in the project plan.

## License

MIT
