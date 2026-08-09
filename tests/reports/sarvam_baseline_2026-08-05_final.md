# Sarvam Baseline Stats Report — 2026-08-05 (full mode)

MODEL_BACKEND=sarvam. Full corpora/harness under `tests/` and `tests/fixtures/`; this file is the human-readable summary — see the matching `.json` for full per-case detail (query/expected/actual/stage for every failure).

## Headline pass rates

| Suite | Total | Pass | Fail | Pass rate |
|---|---|---|---|---|
| 2a_intent_classification | 520 | 332 | 188 | 63.85% |
| 2b_parameter_extraction | 195 | 176 | 19 | 90.26% |
| 2c_inquire_e2e | 76 | 62 | 14 | 81.58% |
| 2d_dispute_narrowing | 30 | 8 | 22 (13 known-gap / 9 unexpected) | 26.67% |
| 2e_decline_narrowing | 30 | 23 | 7 (4 known-gap / 3 unexpected) | 76.67% |

## 2a — Intent classification, by intent

| Intent | Total | Correct | Accuracy |
|---|---|---|---|
| decline | 130 | 82 | 63.08% |
| dispute | 130 | 88 | 67.69% |
| inquire | 130 | 99 | 76.15% |
| out_of_scope | 130 | 63 | 48.46% |

**IMPORTANT — raw pass_rate_pct blends three very different failure modes. Read this breakdown before treating pass_rate_pct as "accuracy":**

- Actionable misroutes (wrong intent, DIRECT/LLM tier — customer actually sent to the wrong feature): **13**
- CLARIFY-tier wrong top-guess (customer only ever sees "please rephrase", never misrouted): 60
- Correct intent but under-confident -> CLARIFY (also just "please rephrase"): 115

-> Real-world wrong-feature misroute rate: 13/520 (2.5%), NOT the headline 36.1% implied by pass_rate_pct alone.

### out_of_scope — safe-handling rate (scoring correction, see DECISIONS.md 2026-08-04)

The raw out_of_scope by_intent accuracy above (35.38%) blends genuine wrong-feature misroutes with CLARIFY-tier "please rephrase" replies, which never call a tool regardless of top-guess (agents/pipeline.py's CLARIFY branch is identical text for every intent) -- i.e. never actually send an off-topic query to a real banking feature. The metric below counts only genuine misroutes as failures:

- Safely handled (correctly out_of_scope, or CLARIFY-tier regardless of top-guess): 128/130 (98.46%)
- Genuine misroute to a real banking intent (DIRECT/LLM tier): 2/130

## 2b — Parameter extraction, by field type

| Field type | Total | Correct | Accuracy |
|---|---|---|---|
| amounts | 38 | 38 | 100.0% |
| categories | 21 | 19 | 90.48% |
| dates | 89 | 85 | 95.51% |
| decline_type | 16 | 13 | 81.25% |
| limit | 1 | 1 | 100.0% |
| merchants | 48 | 46 | 95.83% |
| multi_clause | 31 | 28 | 90.32% |
| negation | 21 | 19 | 90.48% |
| sort_order | 1 | 1 | 100.0% |
| transaction_type | 10 | 10 | 100.0% |

Resolving-source distribution: {"fast": 130, "sarvam_partial": 49, "sarvam": 11, "null": 5}
Target-vs-actual layer mismatches: 48

## 2c — Inquire e2e, by complexity

| Complexity | Total | Correct | Accuracy |
|---|---|---|---|
| multi_clause_2 | 15 | 13 | 86.67% |
| multi_clause_3 | 7 | 5 | 71.43% |
| multi_clause_4plus | 3 | 2 | 66.67% |
| multi_filter | 25 | 20 | 80.0% |
| simple_filter | 15 | 13 | 86.67% |
| single_word | 11 | 9 | 81.82% |

## 2d — Dispute narrowing

Known-gap failures (documented piecemeal state-handling limitation): 13
Unexpected failures (crashes / wrong single selection / re-query-from-scratch regressions): 9

By scenario type:
- cold_start: 5/15 pass (9 known-gap, 1 unexpected)
- inquire_followup: 3/15 pass (4 known-gap, 8 unexpected)

## 2e — Decline narrowing

Known-gap failures (documented piecemeal state-handling limitation): 4
Unexpected failures (crashes / wrong single selection / re-query-from-scratch regressions): 3

By scenario type:
- cold_start_broad: 13/15 pass (2 known-gap, 0 unexpected)
- cold_start_prefiltered: 10/15 pass (2 known-gap, 3 unexpected)

## 2f — Full-pipeline resolution stage distribution

Total cases: 140, resolved without an unhandled exception: 139
Zero-model-call: 63, required a Sarvam call: 77

Resolution stage counts:
- model_tool_selection: 65
- rag_clarify: 37
- extraction_then_clarify_no_model: 25
- model_no_tool_call: 12
- exception: 1

### Latency (ms)

| Stage | n | min | median | p95 | max |
|---|---|---|---|---|---|
| RAG intent classification | 140 | 0.47 | 1.56 | 28.91 | 43.09 |
| Parameter extraction (Layer1/2/3 + fallback combined) | 103 | 0.09 | 933.06 | 48908.64 | 67604.81 |
| Tool-selection model call (Sarvam) | 77 | 9.21 | 2674.22 | 16201.88 | 21119.13 |
| Total turn — zero-model-call cases | 63 | 11.39 | 26.05 | 25377.68 | 50757.35 |
| Total turn — Sarvam-call cases | 77 | 10.98 | 3469.65 | 60283.49 | 74998.47 |
| Total turn — all cases | 140 | 10.98 | 2148.52 | 50757.35 | 74998.47 |

### Unhandled exceptions (1)

- `2a_intent` / `oos-025`: "What's the best way to learn a new language quickly?" -> We apologise for the inconvenience. Our systems are experiencing high traffic at the moment. Please try again in a few moments.

## Baseline comparison

| Metric | Pre-migration baseline | Current | Delta |
|---|---|---|---|
| Intent accuracy | 95.35% | 63.85% | -31.50 |
| Filter accuracy | 69.77% | 90.26% | +20.49 |
| Non-ambiguous e2e accuracy | 68.42% | 81.58% | +13.16 |

Baseline numbers came from the predecessor project's own eval sets. This report's 2a/2b/2c corpora are NEW, independently-authored, and deliberately more adversarial (typos, slang, Hinglish, short fragments) than a curated baseline set typically is -- a lower number here is not automatically a migration regression. Cross-check against DECISIONS.md and re-run the OLD eval sets (tests/e2e_resolution_eval_set*.json, tests/adversarial_robustness_set*.json) unchanged if a same-corpus before/after comparison is needed to isolate a real regression from a harder corpus.
