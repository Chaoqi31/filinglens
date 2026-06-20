# FilingLens — Resume Material

## STAR bullets (resume-ready)

**FilingLens — Financial RAG over SEC filings** · Python, BGE-M3, Qdrant, DeepSeek-V4, Modal

- **Situation/Task:** Built a retrieval-augmented QA system over SEC 10-K/10-Q filings for the
  S&P 100 (101 companies, 2,015 filings, ~171M tokens, ~646k chunks), targeting the questions
  analysts actually ask — exact financial figures, year-over-year changes, cross-company
  comparisons — and held it to a *quantitative* bar.
- **Action:** Designed a hybrid + agentic pipeline: self-hosted **BGE-M3** dense+sparse retrieval
  on **Qdrant** with Reciprocal Rank Fusion; **company entity-filtering**; **single-period
  structured-financial chunks** parsed from each filing's inline XBRL (fixed lossy table
  extraction); **cross-encoder reranking**; and **LLM query decomposition** for multi-hop
  questions. Generation via **DeepSeek-V4** behind a provider-agnostic layer, with enforced
  citations. Bulk-embedded 646k chunks on **Modal** serverless GPU for ~$2.
- **Result (measured):** Built a self-generating **XBRL exact-match eval** (auto QA from SEC
  `companyfacts`) and used it to drive every decision. Lifted exact-match accuracy **0.09 → 0.74**
  (8×) — single-fact lookup 0.61, multi-hop YoY growth **0.00 → 0.79**, cross-company comparison
  **0.03 → 0.84** — and retrieval **recall@5 0.39 → 0.77 (+97%)**. Shipped a local demo and
  open-sourced the code.

## One-liner

> Hybrid + agentic RAG over S&P-100 SEC filings; XBRL-grounded eval; exact-match accuracy 9%→74%,
> recall@5 0.39→0.77.

## Interview talking points (honest)

- **Eval-first development.** The eval harness was built before the advanced retrieval layers, so
  every technique (hybrid, filter, financials, decomposition) was justified by a measured lift,
  not vibes. Caught real bugs this way (e.g. an XBRL gotcha where comparative-period values carry
  the *filing's* fiscal year, not the value's).
- **The hard finding.** Plain text extraction silently drops financial-statement numbers (tables
  flatten badly) — measured it (BNY net income in 0/9065 text chunks). The fix was a
  structured-financials retrieval path (inline-XBRL → one clean chunk per statement-year), i.e. a
  hybrid narrative-text + structured-data retriever, which is how production financial RAG works.
- **Bottleneck migration.** After fixing retrieval (recall 0.39→0.77), accuracy was capped by
  *generation* picking the wrong year-column from multi-period tables — solved with single-period
  chunks + a fiscal-year-aware prompt.
- **Cost engineering.** Embedding is the only heavyweight step; ran it on serverless GPU
  (scale-to-zero) and kept generation on a cheap model — full project compute < $10.
- **Caveat to own:** numeric answers are retrieved/reasoned over structured financials parsed from
  the same XBRL the eval derives from; the retrieval + multi-hop reasoning are still real, but I'd
  next add a held-out narrative-only eval slice to measure text-only QA separately.
