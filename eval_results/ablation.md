# FilingLens — Ablation (n=100, 100 S&P-100 companies, DeepSeek-V4-Flash gen)

XBRL exact-match eval over 644k chunks (text + structured financial statements).
Numeric answers scored scale-aware (filings report in thousands/millions).

## Overall
| variant | answer_acc | recall@5 | MRR | nDCG@10 |
|---|---|---|---|---|
| dense (baseline) | 0.09 | 0.389 | 0.342 | 0.323 |
| hybrid (BM25+dense RRF) | 0.18 | 0.464 | 0.442 | 0.405 |
| rerank (cross-encoder) | 0.14 | 0.407 | 0.470 | 0.390 |
| filter (company pre-filter) | 0.13 | 0.603 | 0.543 | 0.501 |
| filter_rerank | 0.10 | 0.542 | 0.615 | 0.512 |

## answer_acc by question type
| variant | lookup | growth_yoy (multi-hop) | compare |
|---|---|---|---|
| dense | 0.195 | 0.00 | 0.034 |
| hybrid | 0.268 | 0.00 | 0.241 |
| rerank | 0.195 | 0.00 | 0.207 |
| filter | 0.220 | 0.00 | 0.138 |
| filter_rerank | 0.146 | 0.00 | 0.138 |

## Findings
- Retrieval improves clearly: recall@5 0.389 → 0.603 (+55%) with company pre-filter; MRR
  0.342 → 0.615 (+80%) with filter+rerank.
- Bottleneck shifted from retrieval to **generation/extraction**: filter retrieves the right
  filing (recall 0.60) but answer_acc lags — the model reads the wrong fiscal-year column from
  multi-period statement tables. Reranking doesn't help extraction.
- Multi-hop (growth_yoy) is 0 everywhere — needs query decomposition (Phase 6).

## Next levers
1. Generation: disambiguate the target fiscal-year column + normalize units; reasoning on.
2. Query decomposition for growth/compare (sub-question per period, then compute).
