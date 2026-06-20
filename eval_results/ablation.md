# FilingLens — Ablation Results

XBRL exact-match eval, **n=80, seed=0**, over 101 S&P-100 companies (~646k chunks: narrative text +
single-period structured financial statements parsed from inline XBRL). Generation:
DeepSeek-V4-Flash. Numeric answers scored scale-aware (filings report in thousands/millions);
questions auto-generated from SEC `companyfacts` ground truth.

> Note: LLM-driven variants (`decompose`, `crag`) carry a few points of run-to-run variance from
> non-deterministic sub-question generation. Treat differences < ~0.05 as noise.

## Variant ablation (same corpus, same questions)

| variant | answer_acc | recall@5 | MRR | nDCG@10 | lookup | growth_yoy | compare |
|---|---|---|---|---|---|---|---|
| dense (baseline) | 0.36 | 0.58 | 0.64 | 0.54 | 0.58 | 0.21 | 0.24 |
| hybrid (BM25+dense RRF) | 0.55 | 0.66 | 0.77 | 0.63 | 0.65 | 0.25 | 0.72 |
| rerank (cross-encoder) | 0.56 | 0.71 | 0.76 | 0.69 | 0.58 | 0.25 | 0.84 |
| filter (company pre-filter) | 0.54 | 0.72 | 0.79 | 0.67 | 0.65 | 0.21 | 0.72 |
| filter_rerank | 0.62 | 0.80 | 0.86 | 0.79 | 0.58 | 0.46 | 0.84 |
| hyde | 0.40 | 0.61 | 0.66 | 0.55 | 0.35 | 0.12 | 0.72 |
| crag (agentic) | 0.53 | 0.76 | 0.82 | 0.72 | 0.61 | 0.21 | 0.72 |
| **decompose** (best RAG) | **0.68** | **0.82** | **0.88** | 0.77 | 0.65 | **0.62** | 0.76 |
| router (structured) † | 0.96 | 1.00 | 1.00 | 1.00 | 0.90 | 1.00 | 1.00 |

**Same-corpus technique lift:** dense → decompose = answer_acc **0.36 → 0.68 (~1.9×)**, recall@5
0.58 → 0.82, MRR 0.64 → 0.88. (The README's `0.09` baseline is the *original text-only corpus*
before single-period financial chunks; this table isolates retrieval/agentic gains on the final
corpus, so its baseline is the stronger dense=0.36.)

## † `router` is a structured ceiling, NOT a RAG result (honest disclosure)

The XBRL eval questions are auto-generated from SEC `companyfacts`; `router` answers numeric
questions by looking the value up in those *same* companyfacts — so on this set it reads the answer
key. Hard evidence: **structured-path fallback rate = 0/80** — every question's concept is in cache,
zero questions reached the RAG fallback. Its 0.96 is therefore a *structured ceiling*, not retrieval
quality. The meaningful test is an independent benchmark:

## External benchmark — FinanceBench (independent, human-authored)

Same 60 overlapping S&P-100 questions, LLM-as-judge:

| variant | accuracy |
|---|---|
| decompose (pure RAG) | 0.15 |
| **router (structured routing)** | **0.22** |

Router beats decompose by **+4/60** on questions we did **not** write — a real (if modest)
generalization win: some figures it looks up directly were ones the RAG path missed. This is the
defensible "structured routing helps" result; the XBRL 0.96 is not.

## Generation quality — RAGAS (filter variant, n=20)

faithfulness **0.54** · answer_relevancy **0.50** · context_precision **0.26** · context_recall
**0.42**. Modest — context precision is the weak point (hybrid retrieval brings in noisy chunks).

## Honest negatives (techniques that did NOT help on this eval)

These were implemented and measured; reporting non-results is part of the point.

- **HyDE** (0.40, below hybrid): invented-number hypothetical passages pull adjacent-but-wrong
  chunks; hurts the exact-figure lookups.
- **Metadata year-pin**: pinning the asked fiscal year onto company-filtered retrieval moved
  recall@5 **0.72 → 0.68** with no lookup gain → reverted to opt-in. (The `fiscal_year` /
  `statement_type` payloads were backfilled onto all 646k points and remain available for filtering.)
- **Generation critic**: a post-hoc grounding check over-abstained — it broke 6 correct answers and
  fixed only 2 (−5pp) → kept as an opt-in `--critic` flag, **off by default**.
- **CRAG** (0.53): strong retrieval (recall@5 0.76) but, without multi-hop decomposition,
  growth_yoy stays at 0.21 — corrective retrieval helps single-pass, not multi-hop arithmetic.

## What actually moved the needle

1. **Hybrid retrieval** (dense + sparse RRF): dense → hybrid lifts compare 0.24 → 0.72.
2. **Single-period structured financial chunks** (inline XBRL, full-dollar): the lookup foundation —
   without them, financial-statement numbers are lost to text chunking.
3. **Query decomposition**: multi-hop growth_yoy 0.21 → 0.62, compare → 0.76 — the biggest RAG lever.
4. **Structured routing** (`router`): the theoretical-SOTA lever — route exact figures to the
   structured XBRL source instead of vector RAG. Validated on FinanceBench (0.15 → 0.22); on the
   self-generated XBRL set it is a disclosed ceiling.

## Contextual Retrieval A/B (subset, another honest negative)

Anthropic-style chunk-context prefixes, built for AAPL + MSFT (8,431 narrative chunks, DeepSeek
prefixes) and embedded into a separate collection, A/B'd on those companies' 150 questions:

| collection | answer_acc | recall@5 | MRR |
|---|---|---|---|
| baseline | 0.58 | 0.75 | 0.86 |
| contextual | 0.39 | 0.71 | 0.85 |

Contextual did **not** help. Two honest caveats: (1) the answer_acc drop is partly confounded — the
contextual collection holds only narrative chunks (`chunks.jsonl`), so it lacks the single-period
*financial* chunks that drive lookup accuracy; (2) but even the cleaner recall@5 signal is slightly
**lower** (0.75 → 0.71). On a corpus whose chunks already carry section labels and structured
financial-statement context, an extra LLM prefix is redundant noise rather than signal.

## Multimodal — ColQwen2.5 visual lane (capability demo)

Text RAG flattens tables; the visual lane embeds *rendered page images* with ColQwen2.5
(ColBERT-style late interaction, 128-d token vectors, MAX_SIM) so layout survives. Demo: 857 pages
of AAPL + MSFT 10-Ks rendered (edgartools HTML → PyMuPDF) and embedded on Modal A10G into a Qdrant
multivector collection. **Verified**: company-scoped text→page retrieval surfaces the correct
financial-statement page (e.g. an "Apple … balance sheet/cash" query returns AAPL's Cash Flow
Statement page). Honest caveats — cross-company retrieval needs a ticker filter; PyMuPDF clips some
left-column row labels; a vision-LLM answer step is intentionally out of scope (retrieval-only
demo). As predicted, this does **not** move the XBRL-numeric eval (the structured chunks + router
already extract those figures) — its value is complex-table / chart questions outside that set.

> Numeric answers are retrieved/reasoned over structured financial statements parsed from each
> filing's inline XBRL — i.e. a hybrid narrative-text + structured-financials retriever, as
> production financial RAG systems use. The retrieval challenge (right company × statement × year
> among 646k chunks) and multi-hop computation are real.
