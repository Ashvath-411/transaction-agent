# Train/dev/test split policy — e2e resolution eval sets

## Why this exists

Every prior measurement this session (`tests/e2e_resolution_eval_set.json` /
`_v2.json`) was evaluated as a single pool: every change was checked against
the same cases we'd already looked at while designing the fix. That's fine
for a one-off regression check, but the long-horizon goal (51.7% -> 90-95%+)
involves iterative tuning (thresholds, schema, a trained span extractor) —
and tuning against the same set you report on inflates the reported number
without you ever finding out. This split exists so Phase 1-6 tuning happens
on `dev` only, and `test` stays untouched until Phase 6's single, final,
honest measurement.

## Method

- **v1** (`e2e_resolution_eval_set.json`, 174 scorable cases + 11 fragments)
  and **v2** (`e2e_resolution_eval_set_v2.json`, 408 scorable cases) are split
  **independently** — they measure different things (v1: historical
  bug-mined cases; v2: systematic intent x filter-type x phrasing-family
  sweep) and mixing them would blur that distinction.
- Stratified by `(expected_intent, resolution_expected)` — the same key
  `test_e2e_resolution.py` already scores against — so each split preserves
  the intent/bucket mix of the original set. Target ratio 60/20/20.
- Small strata (n < 3) go entirely to `train` — too few cases to safely
  carve out a dev/test example without them being unrepresentative or, worse,
  memorized-by-accident. This affects three v1 strata only (see table below);
  v2 has no stratum below 5, so it splits cleanly everywhere.
- **Fragment cases** (11 in v1, e.g. `"5th one"`) aren't independently
  scorable — they need a prior transaction-list state to resolve against —
  so `test_e2e_resolution.py` already excludes them from scoring. They're
  assigned to `train` unconditionally; they can never leak into a dev/test
  score either way.
- Deterministic: `random.seed(20260727)` in the split script, so re-running
  it reproduces the exact same assignment. The script lives in this
  session's scratchpad, not the repo — the six output files are the
  deliverable; regenerate by re-deriving the same logic if needed.

## Output files

| File | Rows |
|---|---|
| `tests/v1_train.json` | 115 (62.2%) |
| `tests/v1_dev.json` | 35 (18.9%) |
| `tests/v1_test.json` | 35 (18.9%) |
| `tests/v2_train.json` | 244 (59.8%) |
| `tests/v2_dev.json` | 82 (20.1%) |
| `tests/v2_test.json` | 82 (20.1%) |

Each file has the same schema as the source set: `{"description": ..., "cases": [...]}`.

## Per-stratum balance

### v1 (174 scorable + 11 fragments -> train)

| stratum (intent, resolution_expected) | n | train | dev | test |
|---|---|---|---|---|
| (inquire, rag_only) | 45 | 27 | 9 | 9 |
| (decline, rag_only) | 41 | 25 | 8 | 8 |
| (dispute, rag_only) | 29 | 17 | 6 | 6 |
| (out_of_scope, rag_only) | 24 | 14 | 5 | 5 |
| (inquire, needs_gemini_params) | 13 | 7 | 3 | 3 |
| (None, needs_clarify) | 10 | 6 | 2 | 2 |
| (decline, needs_gemini_params) | 8 | 4 | 2 | 2 |
| (dispute, needs_gemini_params) | 2 | 2 | 0 | 0 |
| (dispute, needs_clarify) | 1 | 1 | 0 | 0 |
| (out_of_scope, needs_gemini_params) | 1 | 1 | 0 | 0 |

Three strata (5 cases total) are train-only: `(dispute, needs_gemini_params)`,
`(dispute, needs_clarify)`, `(out_of_scope, needs_gemini_params)`. Dev/test
numbers for dispute-needs-Gemini and the single out-of-scope-needs-Gemini
case will have **zero direct coverage** in v1's dev/test — only v2 covers
those combinations at dev/test time (v2 has no dispute/needs_clarify stratum
at all, and its dispute/needs_gemini_params stratum is large enough — 17 —
to split normally, so this gap is v1-specific and covered by v2).

### v2 (408 scorable, 0 fragments)

| stratum | n | train | dev | test |
|---|---|---|---|---|
| (inquire, rag_only) | 88 | 52 | 18 | 18 |
| (decline, rag_only) | 86 | 52 | 17 | 17 |
| (dispute, rag_only) | 79 | 47 | 16 | 16 |
| (out_of_scope, rag_only) | 64 | 38 | 13 | 13 |
| (inquire, needs_gemini_params) | 43 | 25 | 9 | 9 |
| (decline, needs_gemini_params) | 26 | 16 | 5 | 5 |
| (dispute, needs_gemini_params) | 17 | 11 | 3 | 3 |
| (None, needs_clarify) | 5 | 3 | 1 | 1 |

Every v2 stratum splits cleanly with real dev and test representation.

## Rules going forward

1. **Phases 1-5 (threshold sweep, schema work, training-data generation,
   model fine-tuning, hybrid integration) may only be evaluated/tuned
   against `*_dev.json`.** Never touch `*_test.json` during iteration.
2. **`*_test.json` is read exactly once**, in Phase 6, after all tuning
   decisions are frozen. That single number is the one reported as the
   honest result.
3. `*_train.json` is available for anything that needs labeled examples to
   learn from (e.g. Phase 4's span-extractor fine-tuning) — it is not held
   out from tuning, only `dev`/`test` matter for that distinction.
4. If a later phase needs to regenerate the splits (e.g. eval sets grow),
   redo the stratified split from scratch with the same method and update
   this file's tables — don't hand-patch individual cases between splits.
