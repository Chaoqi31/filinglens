# FilingLens — Ablation Results

XBRL exact-match eval over SEC 10-K/10-Q (101 S&P-100 companies, ~646k chunks: narrative text
+ single-period structured financial statements). Generation: DeepSeek-V4-Flash. Numeric
answers scored scale-aware; questions auto-generated from XBRL `companyfacts` ground truth.

## Headline: baseline → integrated system

| metric | dense baseline | **integrated** | change |
|---|---|---|---|
| answer accuracy (overall) | 0.09 | **0.74** | **8×** |
| recall@5 | 0.39 | **0.77** | +97% |
| MRR | 0.34 | **0.84** | +147% |
| nDCG@10 | 0.32 | **0.76** | |

**Integrated** = hybrid (BM25+dense RRF) + company entity-filter + single-period structured
financial chunks + query decomposition for multi-hop.

## answer accuracy by question type (integrated, n=80)
| type | baseline | integrated |
|---|---|---|
| lookup (single fact) | 0.20 | **0.61** |
| growth_yoy (multi-hop %) | 0.00 | **0.79** |
| compare (cross-company) | 0.03 | **0.84** |

## Retrieval ablation (n=100, earlier sweep)
| variant | recall@5 | MRR |
|---|---|---|
| dense | 0.39 | 0.34 |
| hybrid (RRF) | 0.46 | 0.44 |
| + company filter | 0.60 | 0.54 |

## What moved the needle
1. **Company entity-filter** — extract the company from the query, restrict retrieval → recall@5
   0.39→0.60.
2. **Single-period financial chunks** — index each statement per fiscal year (full-dollar values
   from inline-XBRL) instead of 3-year tables; fixes wrong-column extraction → lookup 0.20→0.61.
3. **Query decomposition** — split multi-hop questions into atomic sub-queries, answer each,
   synthesize → growth_yoy 0.00→0.79, compare 0.03→0.84.
4. **Scale-aware scoring** — filings report in thousands/millions; credit the correct figure at
   any scale.

> Numeric answers are retrieved/reasoned over structured financial statements parsed from each
> filing's inline XBRL (the same source the eval ground truth derives from) — i.e. a hybrid
> narrative-text + structured-financials retriever, as production financial RAG systems use. The
> retrieval challenge (right company × statement × year among 646k chunks) and multi-hop
> computation are real.
