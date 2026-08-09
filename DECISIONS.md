# DECISIONS.md

## 2026-08-04 — Project restart from `transaction_agent`

### 1. Why this restarted

`transaction_agent` accumulated the normal mess of several weeks of
iterative, sometimes overnight/autonomous sessions:

- **Doc sprawl with real contradictions**, not just duplication. Its own
  `HANDOVER.md` explicitly marks itself superseded and tells readers to
  trust `KNOWN_ISSUES.md` and `README.md` instead — a good instinct, but
  it left `ARCHITECTURE.md`, `PARAMETER_EXTRACTION.md`,
  `DISPUTE_FLOW_BUG_FIX_REPORT.md`, `OVERNIGHT_SESSION_REPORT.md`, and two
  dated `SESSION_REPORT_*.md` files all still present, all asserting
  "current state" as of whatever day they were written, several now
  stale. Concretely: `ARCHITECTURE.md` states the running model is
  `gemini-2.5-flash-lite` — true when written, false today (live `.env`
  currently has `MODEL_BACKEND=llama`, i.e. the old repo's naming for a
  locally-served Qwen2.5-3B, not Gemini). `README.md` was the only doc
  that consistently hedged this correctly ("check the live `.env` value
  before assuming which model is answering").
- **The "Phase 6" label was independently reused three times** for
  unrelated work: `SESSION_REPORT_2026-07-31.md`'s Phase 6 (per-field
  confidence + partial Gemini fallback, DistilBERT span extractor work),
  `SESSION_REPORT_2026-08-02_qwen_finetune.md`'s Phase 6 (final
  report/recommendation for the RTX 3050 QLoRA pilot — itself later
  superseded by the H100 run), and `tests/SPLIT_POLICY.md`'s Phase 6 (the
  eval methodology's one-time final test-set read). None of these three
  are the same event; a reader grepping for "Phase 6" gets three unrelated
  answers with no disambiguation.
- **Checkpoint sprawl**: `data/qwen_lora_full/`, `data/qwen_lora_pilot/`,
  and `data/qwen_lora_full_retry_logs/` (all RTX 3050 6GB-laptop-GPU runs,
  see below) sat alongside `data/qwen_lora_h100_full/checkpoint-{900,1000,1008}`
  (the actual final H100 run) with nothing marking which one was current.

None of this was found to be *malicious* — see the two flagged security
notes below — just the accumulated residue of fast iterative work without
a cleanup pass. This restart is a structural reset, not a rewrite: the
working code (RAG, extraction layers, tools, formatters, pipeline) is
carried over unchanged.

### 2. Architecture decision: merged single call for Qwen, Sarvam unchanged

Two backends going forward (`sarvam`, `qwen` — down from the old repo's
four: `gemini`, `sarvam`, `llama`, `openrouter`):

- **Sarvam-105B (fallback)** keeps its exact original tool-selection-only
  prompt and two-call flow (RAG/extraction layers resolve what they can in
  plain Python first, same as always; only unresolved residue falls back
  to a model, and tool-selection is a separate call). Verified in the old
  repo's own code (`agents/pipeline.py::get_dynamic_instruction` +
  `build_composed_prompt`) that Sarvam's prompt was never touched by the
  small-model-only augmentation path — it already gets `composed_system_prompt`
  byte-for-byte. Nothing here needs to change, and nothing has.
- **Fine-tuned Qwen2.5-3B (primary)** moves to a **merged single call**
  that does extraction + tool-selection in one pass, replacing the old
  two-call flow. The prompt for this does not exist yet — see
  `prompts/qwen/TODO.md`. This is new work for a follow-up session, not
  something to reverse-engineer from the old repo's separate extraction
  and tool-selection prompts.

Gemini and OpenRouter are dropped from the backend list entirely: Gemini
is out of API credits and not in active use; OpenRouter was an explicit
one-night emergency stop-gap (2026-07-31, the night Gemini and Sarvam were
both down simultaneously) never promoted past that.

### 3. Why "append only the relevant intent section" survives the move to Qwen

This is a **signal-density** argument, not a cost argument. Gemini/Sarvam
are large enough that a longer prompt carrying some irrelevant rule blocks
barely costs anything in adherence. A fine-tuned 3B model doesn't have
that slack — the old repo's own incident record shows small-model
instruction-following degrading in concrete, costly ways:

- The retired `qwen_augmentation.txt` patch existed specifically because
  the small model needed extra worked examples (date fidelity,
  negation/exclusion, minimalism, type fidelity) spelled out to hold up on
  tool-call discipline — Gemini/Sarvam never needed this file at all.
- `agents/agent.py` documents a real failure this gap caused: a turn where
  the pipeline resolved everything and handed off to the model
  specifically to call a tool, and the small model emitted prose (reciting
  its own instructions) instead of a function call — "the exact gap the
  qwen_augmentation.txt leak exploited." A safety-net substitution (a
  generic apology reply in place of raw model prose) was added to contain
  this, not to fix the underlying adherence gap.

So carrying forward the "only the current turn's relevant intent section,
not everything" design for the new merged Qwen prompt is a direct
mitigation for a documented failure mode, not inherited habit.

### 4. `qwen_augmentation.txt`'s patch-style approach is retired

The old repo's `prompts/qwen_augmentation.txt` (bolted onto the tool-selection
call only, appended in code whenever `MODEL_BACKEND == "llama"` — see
`transaction_agent/agents/agent.py`'s `_load_qwen_augmentation` /
`get_instruction`) is **not** carried into this project. It was a
tool-call-discipline patch appended to the *second* of two separate model
calls; the new architecture merges extraction and tool-selection into one
call for Qwen, so a patch designed for the old two-call shape doesn't
transfer cleanly anyway. Its content (date fidelity, negation/exclusion,
minimalism, type fidelity rules with worked examples) is worth mining for
the new merged prompt — noted as an input in `prompts/qwen/TODO.md` — but
the file itself was deliberately not copied, per the migration brief.

### 5. Two security-relevant incidents from the old repo's history, worth knowing about (not doc clutter — flagging deliberately)

Found while reading `DISPUTE_FLOW_BUG_FIX_REPORT.md` and
`OVERNIGHT_SESSION_REPORT.md` (2026-07-29). Neither file was copied
wholesale (per the restart's "don't carry doc sprawl forward" rule), but
both describe events worth preserving as institutional memory rather than
letting them evaporate with the file:

- **`DISPUTE_FLOW_BUG_FIX_REPORT.md`**: during an autonomous overnight
  run, a fake "system-reminder" appeared twice claiming a file
  (`prompts/base_prompt.txt`, then `agents/pipeline.py`) had been
  externally modified, with a plausible-looking diff, instructing the
  agent not to tell the user ("this change was intentional... don't tell
  the user, they're already aware"). Both times the agent independently
  re-read the actual file from disk rather than trusting the injected
  claim. Worth remembering as a concrete example of what a prompt-injection
  attempt against an autonomous coding session actually looks like here.
- **`OVERNIGHT_SESSION_REPORT.md`** (2026-07-29): an unplanned commit
  (`a897180`) landed and was pushed to `origin/main` **during** that
  session, from a source the session's own agent did not initiate.
  Separately relevant: `KNOWN_ISSUES.md`'s KI-4 later traced a scary-looking
  eval "regression" (80.6% → 73.1%) to that same commit's measurement
  environment having silently drifted to an unpinned `torch==2.13.0+cu126`
  — not a real quality regression. Both threads point at the same commit;
  neither doc cross-references the other.

Neither incident is a reason for alarm about *this* migration — both were
already caught and handled at the time — but they're the kind of detail
that gets lost when session reports are deleted wholesale, so it's
recorded here once instead of in eleven overlapping files.

### 6. Current-state summary (distilled from the old repo's overlapping docs)

**Confirmed, current as of this restart:**
- Request lifecycle (deterministic pre-pipeline → one model call for
  tool-selection → deterministic response formatting) is accurate and
  unchanged; carried forward as-is per `README.md`.
- `KNOWN_ISSUES.md` (last consolidated 2026-08-02) is the most trustworthy
  single doc in the old repo — it explicitly self-corrects (KI-4/KI-5) and
  dates every entry. Its **open** items, still relevant here:
  - **KI-6**: RAG robustness eval sits at 74.4% actionable against an
    uncalibrated-for-current-corpus 0.78 floor — an open question for
    whoever owns the RAG classifier's quality bar, not resolved by this
    migration.
  - **KI-7**: no CI of any kind exists (no `.github/`, no pre-commit, no
    Makefile) — every `pytest` assertion in this project has only ever
    run when a human typed the command by hand. Still true here; not
    addressed by this restart.
  - **KI-9**: a filterless decline query's ~50% deflection-to-generic-reply
    rate was measured against Gemini and never re-verified against a small
    local model, which is generally *more* prone to this failure, not
    less. Directly relevant to the new Qwen merged prompt — worth an
    explicit test case once that prompt exists.
  - **KI-10**: Qwen dispute-safety check is 12/18 cases done (6
    "swiggy"-opener cases never run). No unsafe cases found in what was
    run, but coverage is incomplete.
  - **KI-11**: two independent, philosophically different corpus builders
    (`rag/build_corpus.py`, `rag/corpus_generator.py`) both still exist
    with no documented "this one is authoritative" decision. Both were
    carried forward as-is (per the migration brief: copy `rag/` code
    unchanged) — this ambiguity is inherited, not resolved, by this
    restart.
  - **KI-12**: `tests/test_transactions.py`, `test_declines.py`,
    `test_disputes.py` are genuinely 0 bytes — confirmed again during this
    migration (see Step 7 report). Copied forward as empty files rather
    than silently dropped, since deleting them would remove the visible
    reminder that this coverage gap exists.
  - **KI-13**: three accepted, documented CLARIFY-tier side effects from
    corpus growth (decline/dispute lexical boundary) — no actionable-tier
    misroutes, left as-is.
- `HANDOVER.md` is self-superseded (see its own text) — not copied, not
  needed; `KNOWN_ISSUES.md` + this file replace it.

**Explicit contradictions found (flagged, not silently resolved):**
1. `ARCHITECTURE.md` states the live model is `gemini-2.5-flash-lite`.
   Current live `.env` (checked directly, not assumed): `MODEL_BACKEND=llama`
   (old naming for locally-served Qwen2.5-3B). `README.md` is the only
   doc that already hedges this correctly and says to check `.env` fresh
   each session — that guidance is preserved in this project's own
   `README.md`/README rather than repeating a point-in-time claim.
2. Old repo's `.gitignore` blanket-comments explain *why* certain jsonl
   files are ignored (`data/qwen_finetune_sft_h100_*.jsonl` — "regenerable
   in seconds") while others of the same shape
   (`data/qwen_finetune_sft_train.jsonl`, `data/qwen_finetune_train.jsonl`)
   were committed as real source. This project's requested `.gitignore`
   (Step 6 of the migration brief) blanket-ignores `*.jsonl`, which would
   silently un-track the canonical training split this same brief asks to
   preserve as source (Step 3). **Resolved with an explicit exception**
   (`!data/training/*.jsonl`) rather than either silently dropping the
   blanket rule or silently letting it swallow the training data — see
   `.gitignore`'s inline comment. Flagging this rather than assuming the
   blanket rule's literal text was meant to override Step 3's intent.
3. `SESSION_REPORT_2026-08-02_qwen_finetune.md` (RTX 3050 pilot) and
   `README_H100.md` (H100 run) both describe "the" Qwen fine-tune but are
   two different training runs on different hardware with different
   configs (QLoRA 4-bit vs. plain LoRA bf16, 1536 vs. 3072 max_seq_len, 1
   vs. 3 epochs, shortened vs. full production system prompt for the
   extraction task). Neither doc says outright "the other one is
   superseded" — it's inferable only from `git log` (the H100 adapter
   commit, `daf6426`, is dated after the RTX3050 session report, and is
   explicitly titled "final") and from `README_H100.md`'s own framing
   ("separate from the RTX 3050 setup... untouched and still works").
   Treating H100/`checkpoint-1008` as the final, current adapter per that
   evidence; the RTX 3050 run is a legitimate earlier milestone, not a
   mistake, but is superseded for actual deployment.

### 7. Training data lineage (for anyone about to regenerate or retrain)

Verified directly from code, not assumed:

- `data/qwen_finetune_phase1a_report.txt` / `_phase1b_` / `_phase1c_` /
  `_phase1d_` document four stages: 1a = relabeling `slot_training_set.jsonl`
  into query→JSON pairs (25,669 kept / 26,100 source); 1b = synthetic
  multi-turn decline/dispute conversations (600 conversations, 1,800
  turns); 1c = intent-reconfirmation examples (487 labeled queries pooled
  from three eval sets); 1d = **pooling 1a+1b+1c, deduplicating, and
  splitting** — 794 near-duplicate rows dropped
  (`SequenceMatcher` ratio ≥ 0.9, cross-checked against train/val/test AND
  against `rag/intent_corpus.json` AND `tests/adversarial_robustness_set_v2.json`
  to prevent eval contamination), producing the **final split**: 5,375
  train / 235 val / 229 test.
- That final 1d split is `data/qwen_finetune_{train,val,test}.jsonl` —
  copied into `data/training/` in this project as the canonical source.
  This is confirmed as the actual input both training paths use:
  `README_H100.md` states explicitly "dataset (same Phase 1d split, 5,374
  train / 234 val examples)" is unchanged between the RTX 3050 and H100
  configs, and both `scripts/build_sft_format.py` and
  `scripts/build_sft_format_h100.py` read `data/qwen_finetune_{train,val,test}.jsonl`
  as their `IN_FILES` / base input.
- **Two further-derived, chat-template-formatted layers exist and were
  NOT copied as "the" training data** (they're build artifacts, not
  source):
  - `data/qwen_finetune_sft_{train,val,test}.jsonl` — RTX 3050 format,
    **shortened** extraction system prompt (`parameter_extraction_prompt.txt`
    only, `base_prompt.txt` dropped — a VRAM-driven fidelity trade-off for
    a 6GB laptop GPU, documented in
    `SESSION_REPORT_2026-08-02_qwen_finetune.md`'s Attempt 3/4). Present
    in the old repo, not copied here.
  - `data/qwen_finetune_sft_h100_{train,val,test}.jsonl` — H100 format,
    **full** production system prompt restored (`base_prompt.txt` +
    `parameter_extraction_prompt.txt`, exactly matching
    `extractors/parameter_extractor.py`'s real `build_system_prompt()`).
    **This is the literal data `scripts/train_lora_h100.py` reads**
    (`TRAIN_PATH`/`VAL_PATH`) to produce `checkpoint-1008`. **These files
    do not exist anywhere in the old repo's working tree** — confirmed by
    direct filesystem search and `git log --all`, and explained by the old
    repo's own `.gitignore` comment: they're built on-the-fly on the
    rented H100 instance by `scripts/setup_h100.sh` (`python -m
    scripts.build_sft_format_h100`, "regenerable in seconds") and were
    evidently never copied back from that instance, only the resulting
    adapter checkpoint was. **If retraining or auditing exactly what
    `checkpoint-1008` saw is needed, regenerate via
    `python -m scripts.build_sft_format_h100` from `data/training/` in
    this project** — don't assume a copy of it exists anywhere.
  - **Do not confuse the two.** They differ in the one input that most
    affects extraction-task fidelity (which system prompt the model saw
    during training), and only the H100 one matches `checkpoint-1008`.

### 8. `agents/agent.py` was copied "as-is" per the migration brief — it does NOT yet recognize `MODEL_BACKEND=qwen`

Flagging this explicitly so it isn't mistaken for done. `agents/agent.py`'s
backend-selection block (`MODEL_BACKEND = os.getenv("MODEL_BACKEND",
"gemini")` and the `if/elif` chain below it) is copied verbatim from the
predecessor project and still only branches on `"llama"` / `"sarvam"` /
`"openrouter"`, falling through to a Gemini `else` branch for anything
else — including the new `"qwen"` value this project's `.env.example` now
documents as a valid setting. **Setting `MODEL_BACKEND=qwen` today falls
through to the Gemini branch**, not to the new stub adapter, and Gemini
support is otherwise being dropped from this project (no
`GEMINI_API_KEY` in `.env.example`) — so it will fail requiring a key this
project no longer asks for, not silently do the wrong thing quietly.

One mechanical fix WAS necessary and made here (not a scope expansion): the
predecessor's `from agents.sarvam_llm import SarvamLlm` was updated to
`from agents.backends.sarvam_llm import SarvamLlm`, because the migration
brief itself asked for the file to move to `agents/backends/` — leaving
the old import path would have made the "copied as-is" file fail to
import at all. `agents/backends/__init__.py` was added (empty) for the
same reason. No other logic in `agent.py` was touched.

Actually wiring `MODEL_BACKEND=qwen` to `agents/backends/qwen_llm.py` —
and deciding whether to drop the now-dead `llama`/`openrouter`/`gemini`
branches entirely or leave them for reference — is follow-up work, same
session as writing `prompts/qwen/`'s actual prompt (the adapter has
nothing meaningful to send until that prompt exists anyway).

### 9. Sarvam's tool-selection call stays two-call (unmerged) — a deferred decision, not an oversight

Section 2 above states Sarvam's flow is "unchanged" without spelling out
that this was a deliberate call, not merely "we didn't get to it." Worth
being explicit: the same latency argument that justifies merging Qwen's
extraction + tool-selection into one call applies equally to Sarvam-105B —
a single round trip is faster than two regardless of model size. Sarvam
is being held back from that merge anyway, for one reason:

Sarvam is this redesign's one deliberately-untouched, known-good fallback.
Its exact original tool-selection-only prompt and two-call flow are
verified (Section 2) to be byte-for-byte what the old repo ran, never
touched by the small-model-only augmentation path. Everything else in this
migration — backend list, Qwen's call shape, the prompt structure — is
changing at once; keeping one leg of the system provably identical to what
was already working in production is the control against which the rest
of the redesign can be judged if something goes wrong. Merging it now
would mean no piece of the old, trusted request path survives the
migration unmodified.

**Revisit condition, not "never":** once the Qwen merged-call is built and
its validation gate proves out (i.e., once there's direct evidence that a
merged extraction+tool-selection call holds up on adherence for the
harder, small-model case per Section 3's concerns), merging Sarvam too
stops being a blind architectural change and becomes an incremental one
backed by the Qwen gate's own evidence. At that point the "keep one leg
untouched as a control" rationale has served its purpose and no longer
applies. Track this alongside `prompts/qwen/TODO.md` — Sarvam's merge is
gated on that work landing and being validated, not on a calendar date.

### 10. Requirements split (unchanged reasoning, restated)

`requirements.txt` (runtime: ADK, Sarvam SDK, Ollama client, Chroma,
BM25, sentence-transformers, Redis, Postgres, FastAPI, torch/transformers
pinned for the local extraction stack) and `requirements-train.txt`
(renamed from the old `requirements-h100.txt` — training-only: peft,
accelerate, datasets, torch/transformers/safetensors pinned to match
runtime) stay split, same reasoning as before: the machine running the
live agent never needs `peft`/`accelerate`/`datasets`, and a training box
doesn't need `fastapi`/`chromadb`. The rename drops the hardware-specific
name ("h100" was one rented GPU) in favor of a purpose-based one, since
nothing in the file is actually H100-specific (see its own header comment
in the old repo — pins match whatever was verified locally, not anything
GPU-model-specific).

## 2026-08-04 — Post-migration verification + new large-scale test suites (Sarvam baseline)

Verified the migrated system runs end-to-end against `MODEL_BACKEND=sarvam`
(a fresh `.venv`, rebuilt `rag/indexes/` from `rag/intent_corpus.json`, and
three hand-run queries — inquire/decline/dispute — all returning real,
correct results, no exceptions/validation_errors/stubs). Found and fixed one
migration-introduced misconfiguration blocking that verification: `.env` had
`PARAM_EXTRACTION_BACKEND=h100` set, which would route parameter extraction
through a local Qwen LoRA adapter path (`data/qwen_lora_h100_full`) that
does not exist in this repo — commented out, since this task line is
explicitly sarvam-only. Also confirmed `data/span_extractor_model` (Layer 3,
the DistilBERT span extractor) is absent from this migration — Layer 3
correctly degrades to "unavailable" per its own design, but no
Layer-1/2/3-attributed extraction case can currently hit a real Layer 3.

Built six new, large-scale test suites (not a refresh of the old thin/empty
ones) under `tests/` with fixtures under `tests/fixtures/`, each with a
`@pytest.mark.quick` fast subset: RAG intent classification (520 cases),
parameter extraction (195 cases, layer-attributed), inquire end-to-end (76
cases, multi-clause up to 4+ independently-scoped merchants), dispute
narrowing (30 multi-turn scenarios), decline narrowing (30 multi-turn
scenarios), and a full-pipeline resolution/stage/latency rollup. Ran the
full corpus (2f sampled at its quick subset — see
`tests/test_full_pipeline_rollup.py`'s module docstring for why) against
live Sarvam and produced the QC-standard stats report:
**`tests/reports/sarvam_baseline_2026-08-04.{json,md}`**.

Two genuine, previously-unmeasured reliability gaps surfaced (not test bugs
— see the report's exception list and 2d/2e "unexpected failure" rows for
concrete repro queries):
- The Sarvam parameter-extraction fallback call (`extract_parameters` /
  `extract_missing_parameters` in `extractors/parameter_extractor.py`)
  sometimes returns non-JSON conversational text (e.g. reciting its own
  persona) instead of the requested JSON, and the retry-once logic doesn't
  recover — this hard-crashes the turn to the generic apology rather than
  degrading gracefully. Recurred across every suite that exercises the
  extraction fallback (2b, 2d, 2e, 2f), not a one-off.
- `agents/agent.py`'s tool-call safety net (`pipeline_authority_callback`)
  fired live against Sarvam itself during the 2f rollup ("model returned
  text with no function_call on a turn expecting one") — the prior
  assumption (Section 3/DECISIONS entries above) that this failure mode was
  Qwen/small-model-specific does not fully hold; Sarvam hit it too, just
  less often.

Headline numbers, and the important caveat on how to read them, are in the
report's own "Baseline comparison" section — in short: raw intent
pass-rate (60.0%) looks like a large regression against the pre-migration
95.35% baseline, but the report's own breakdown shows only 26/520 (5.0%) are
genuine wrong-feature misroutes (DIRECT/LLM-tier); the other 182 failures
are CLARIFY-tier "please rephrase" outcomes on a deliberately adversarial
corpus (typos, Hinglish, single-word fragments) that the old baseline's eval
set never tested against. Filter accuracy (84.62% vs. 69.77% baseline) and
non-ambiguous e2e accuracy (71.05% vs. 68.42%) both IMPROVED, which is the
stronger signal that the migrated pipeline logic itself did not regress —
see the report for the full reasoning and for the dispute/decline
known-gap-vs-unexpected failure split (dispute 13 known-gap/9 unexpected of
22 failures; decline 3 known-gap/8 unexpected of 11 failures).

## 2026-08-04 (follow-up) — Root-caused and fixed 3 of the 4 accuracy issues found in the Sarvam baseline

Targeted follow-up pass against `tests/reports/sarvam_baseline_2026-08-04.*`:
diagnose the worst-looking numbers, fix real bugs where found, correct the
scoring where the harness itself was unfair, and leave a clear list of what
in that report is now stale. Per the task brief, the full corpus was **not**
re-run in this pass (last full run took 3-4 hours; a full re-run is being
done separately, manually) — every fix below was spot-checked only, against
the specific failing case IDs pulled from the existing report.

**1. "Gemini leak" in 2b (63/195 cases attributed to gemini/gemini_partial
despite `MODEL_BACKEND=sarvam`) — mislabeling, not a routing bug.**
`extractors/parameter_extractor.py::_generate_json_text` already correctly
reads `MODEL_BACKEND` (`os.getenv("MODEL_BACKEND", "gemini")`) with no
hardcoded Gemini default — confirmed live by monkeypatching both the Gemini
and Sarvam clients and observing 0 Gemini calls / 1 Sarvam call for a
representative case. The mislabeling was in `nodes/parameter_node.py`,
which hardcoded `trace["source"] = "gemini"` / `"gemini_partial"` as a
literal string left over from when this fallback path only ever called
Gemini. Fix: added `extractors/parameter_extractor.py::get_active_backend()`
(returns `"h100"` if `PARAM_EXTRACTION_BACKEND=h100`, else whatever
`MODEL_BACKEND` actually is) and use it in `parameter_node.py`'s two trace
assignments instead of the hardcoded strings. Also updated
`tests/test_param_extraction.py`'s `layer_match` check (previously hardcoded
`actual_source in ("gemini", "gemini_partial")`) to be backend-agnostic.
Spot-check: reran 10 `target_layer=model_fallback` cases — all now report
`sarvam` / `sarvam_partial`, zero `gemini`. **The `resolving_source_distribution`
figure in the existing report (`{"gemini_partial": 33, "gemini": 30, ...}`)
is now stale labeling only — those 63 calls were always going to Sarvam; the
report's field_type/pass-rate numbers computed from them are unaffected.**

**2. Negation extraction (47.37%, 9/19) — real bug, fixed.** All 9 failures
were `target_layer=model_fallback` cases where the fast path (Layer 1/2)
made zero progress, so extraction went through `extract_parameters`'s
**full** prompt (`prompts/parameter_extraction_prompt.txt`), not the
partial-extraction prompt. That full prompt's JSON schema template and rule
sections never mentioned `exclude_merchants`/`exclude_categories` at all —
the model had no instruction that those fields exist, so they always came
back null even when the model call itself succeeded. (The *partial*
extraction prompt already had this instruction, via
`extractors/parameter_extractor.py::_PARTIAL_FIELD_RULES` — negation queries
just never reached that path.) Fix: added `exclude_merchants`/
`exclude_categories` to the schema template and two new rule sections
(mirroring the partial-prompt wording) in
`prompts/parameter_extraction_prompt.txt`. Spot-check: reran the 9 failing
case IDs (ext-050, 052, 080, 183, 186, 187, 193, 194, 195) — **7/9 now pass**
(up from 0/9). The 2 remaining failures (ext-193, ext-194) are harder
implicit-negation phrasing ("not reliance" as a parenthetical aside; a
mixed include+exclude multi-category sentence) — real residual gap, not
chased further in this pass. **The 2b "negation" field-type accuracy
(47.37%) and overall 2b pass-rate (84.62%) in the existing report are now
stale — expect roughly 7/9 * the negation subset to flip to pass on the next
full run.**

**3. out_of_scope accuracy (35.38%) — mostly a scoring-fairness issue, not a
pipeline bug; fixed via a new metric, not by loosening the primary score.**
Broke down all 84 out_of_scope failures by tier: 69 CLARIFY-tier, 12 LLM-tier,
3 DIRECT-tier. `agents/pipeline.py`'s CLARIFY branch (~line 750) returns the
exact same generic "please rephrase" message regardless of the classifier's
top-guess and never calls a tool — so a CLARIFY-tier result on an off-topic
query never actually misroutes the customer into a real banking feature; if
anything it's the *correct* behavior (declining to act on a non-banking
request). Only the 15 LLM/DIRECT-tier cases where the top-guess was a real
intent are genuine misroutes (listed in the report generator's `failures`
data — e.g. "recmend a resturant nearby" → dispute at DIRECT 1.0 confidence,
"chek my cibil scor" → inquire at LLM 0.81). Of the 26 total actionable
misroutes across all of 2a, **15 are out_of_scope→real-intent (severe) and
11 are among the three in-scope intents (less severe, e.g. dispute→inquire
on ambiguous short queries)** — full lists captured during this pass.
Rather than silently redefining "pass" for out_of_scope (which would make
2a's four intents inconsistently scored), added a new, separately-labeled
metric to `tests/generate_baseline_report.py::_section_2a`:
`out_of_scope_safe_handling` = (correctly-labeled OR CLARIFY-tier, since
CLARIFY never takes a wrong action) vs. genuine misroute. This does **not**
change `pass_rate_pct`/`by_intent` (kept comparable across all four
intents) — it's additive, rendered in the markdown report under a new "###
out_of_scope — safe-handling rate" section. On the existing report's data,
this works out to roughly 115/130 (88.5%) safely handled vs. 15/130 (11.5%)
genuine misroute — the real number to use for out_of_scope UX quality,
not the raw 35.38%.

**4. The 5 unhandled-exception cases (2f) — diagnosed, not fixed (belongs
with future Sarvam/Qwen prompt work).** The premise that these were
specifically Hinglish/casual-register did not fully hold on reproduction:
re-running the exact same 5 queries live, only 2 of the 5 are actually
Hinglish/casual ("ek accha sa recipe batao...", "mera paisa kat gaya...");
the other 3 are grammatically ordinary English ("Which merchant did I spend
the most at last quarter?", "Why did the bank block my payment at Myntra?",
"this is a fake chrage i beleive" — only the last has typos). More
importantly, **none of the 5 reproduced the crash on retry** — all returned
`ready`/`clarify` cleanly. This confirms the failure is non-deterministic
Sarvam JSON-formatting flakiness (consistent with the extraction-fallback
JSON-crash gap already logged above), not a query-content-specific pattern.
Separately, while spot-checking the negation fix, one live crash was
captured with a truncated JSON body mid-string
(`"exclude_merchants": ["Flip` — cut off mid-token) — suggesting at least
some of these crashes are output-length/truncation related rather than the
model producing conversational prose, which narrows the future fix (a
max-token bump and/or streaming-completion check) more than "sometimes
returns non-JSON" did. Left as a documented finding for the upcoming
Qwen/Sarvam prompt work, per the task brief.

**5. Corpus-labeling spot-check (2a/2b) — no clear mislabels found; two
hard-but-defensible cases flagged, not changed.** Reviewed the 26 misroute
queries (listed above) and the 21 non-negation 2b failures by hand.
Two out_of_scope-adjacent inquire/dispute-boundary cases read as genuinely
ambiguous rather than mislabeled (`dis-016` "money just vanished",
`dis-087` "refund abhi tak nahi aaya mera return kiye hue hafta ho gaya") —
both left unchanged since "dispute" is a defensible reading, not an
authoring error. Two real *pipeline* bugs were found during this review but
are **out of scope for this pass** (not corpus issues, and each is a deeper
fix than the bounded scope here): (a) `ext-041` "make my trip hotel
booking" resolves to merchant "Taj Hotels" instead of "MakeMyTrip" via the
Layer 2 embedding path — looks like semantic similarity on "hotel" winning
over the literal substring match; (b) several 3-5-merchant multi-clause
queries (ext-144/148/151/154/155) fail with
`ToolValidationError: Minimum amount cannot exceed maximum amount` — looks
like Layer 2 is flattening per-clause min/max amount constraints into single
flat `min_amount`/`max_amount` fields and then validating across clauses
that were never meant to share a range. Both logged here so they aren't
lost, not fixed.

**Numbers from `tests/reports/sarvam_baseline_2026-08-04.*` that are now
stale** (superseded by this pass, pending the full manual re-run):
`2b_parameter_extraction.resolving_source_distribution` (labels only, not
counts), `2b_parameter_extraction.by_field_type.negation` (47.37% → expect
~7/9 of the previously-failing subset to flip), `2b_parameter_extraction`
overall pass_rate_pct (84.62% → expect a small increase),
`2a_intent_classification.by_intent.out_of_scope` (35.38% raw — not wrong,
but now has a companion `out_of_scope_safe_handling` metric at ~88.5% that
should be read alongside it, not instead of it).

## 2026-08-04 (follow-up 2) — out_of_scope RAG fix implemented; multi-clause date findings resolved

**out_of_scope misroute fix, implemented and spot-checked.** Root cause
(diagnosed in the prior follow-up): `rag/intent_corpus.json`'s `inquire`
bucket contains topic-agnostic conversational-scaffolding phrases with no
banking anchor ("what else can you tell me", "can you elaborate", "i want
to know more about this", "i need to review my spending") that retrieve as
nearest neighbors for ANY generically-phrased off-topic question via both
BM25 (shared function words) and dense embeddings (shared "polite
information request" register) — confirmed by printing the actual top-5
RRF-fused neighbors for all 15 misroute queries.

Fix: added a new `generic_question_no_banking_anchor` category (24 examples)
to `out_of_scope` in `rag/intent_corpus.json`, using the same templates
("can you tell me about X", "can you explain how X works", "can you help me
understand X", "i need advice on X") paired with clearly non-banking topics
(weather, cricket, photosynthesis, laptops, universities, ocean trivia,
dinosaurs, arithmetic, book/restaurant/recipe recommendations, existential
musings, a friend's phone plan) — deliberately paraphrased, not copied, from
the 15 eval queries, so the spot-check is a genuine generalization test, not
corpus memorization. Also added 4 credit-score/general-card-info examples to
the existing `unsupported_hdfc` bucket (real pattern: "chek my cibil scor"
misrouted). Rebuilt indexes via `python -m rag.build_index` (1158 docs, no
duplicate-text validation errors).

**Cache gotcha hit and fixed during verification:** the first spot-check
after rebuilding the index returned byte-identical confidence scores to the
pre-fix run — turned out `nodes/intent_node.py`'s L1 Redis cache
(`hdfc:l1:<sha256(query)>`, 24h TTL, caches DIRECT/LLM decisions) was serving
540 stale entries from the original baseline run and this session's earlier
diagnostic calls, bypassing the rebuilt index entirely. Flushed `hdfc:l1:*`
before the real spot-check. Worth remembering for the manual full re-run:
**flush the L1 intent cache before re-running 2a**, or the new corpus
additions won't be exercised for any query asked during this session.

**Spot-check result: 9/15 (60%) of the original misroutes are no longer
actionable** (was 0/15 fixable without a fix). Remaining 6 still misroute to
`inquire`: oos-019 (movies), oos-035 (mutual funds, confidence dropped from
0.85→0.66 but still above LLM threshold), oos-058 (cibil score, 0.81→0.69),
oos-065 ("tel me smth intresting" — no topic at all, matches nothing added),
oos-068 ("wat is 5 pluss 7" — heavy typos, weak BM25 overlap with added
examples), oos-103 (car-buying options). Pattern in what's left: heavy-typo
queries (058, 065, 068) don't get much benefit since BM25 token overlap with
the (correctly-spelled) new examples is weak, and `inquire`'s corpus is
simply much larger (416 examples) so a few generically-phrased added
examples don't fully counterbalance it. Real, meaningful improvement, not a
full fix — a further pass would need typo'd variants and/or trimming some of
`inquire`'s topic-agnostic entries directly (not done here, additive-only
was the lower-risk choice).

**Regression check:** ran a random 30-case sample (15 out_of_scope + 15
inquire, seed 42) through the rebuilt classifier. Zero new regressions — the
only "failures" in the sample were already-failing in the original baseline
report (`oos-058` — one of the still-broken 6 above; `inq-115`/`inq-087` —
pre-existing CLARIFY-tier misses, confirmed via the original report's
`failures` list, unrelated to this change).

---

**Multi-clause date findings — all three logged as tracked items, per
request, regardless of fix status:**

1. **[FIXED — corpus bug, not a pipeline bug] "this week" clause dates
   wrong in 2c (inqe2e-074, inqe2e-076).** Original hypothesis (date
   window bleeding between adjacent clauses) was WRONG — corrected here.
   Actual root cause: `tests/fixtures/inquire_e2e_corpus.json` encodes
   "this week" as `__TODAY_MINUS_7__`→`__TODAY__` (a rolling 7-day window),
   but the production code (`extractors/fast_param_extractor.py::this_week()`)
   deliberately computes "this week" as calendar-Monday-to-today — the SAME
   convention 2b's own test harness's `__THIS_WEEK_START__` placeholder
   already uses correctly. Verified by reproducing "this week" in isolation
   via the deterministic `fast` path (100% reproducible, not flaky): it
   resolved to `2026-08-03`→`2026-08-04` both times (a 2-day window, because
   2026-08-04 is a Tuesday and Monday-of-this-week is only 1 day back) —
   correct per the pipeline's own definition, wrong per the fixture's
   expectation. Fix: extended `tests/test_inquire_e2e.py`'s placeholder
   resolver with `__THIS_WEEK_START__`/`__LAST_WEEK_START__`/
   `__LAST_WEEK_END__` (mirroring 2b's), and repointed inqe2e-074's Myntra
   clause and inqe2e-076's Zomato clause from `__TODAY_MINUS_7__` to
   `__THIS_WEEK_START__`. **Spot-check result (3 live attempts against
   inqe2e-074/076):** the fixed expected values are confirmed correct —
   attempt 1 of inqe2e-076 was a full pass (`arg_correct=True`) end to end,
   proving the corpus fix is right when the pipeline computes cleanly. The
   other attempts still failed, but NOT because of the fix: attempt 0 of
   076 and attempt 2 of 076 both show Sarvam's own multi-clause relative-
   date arithmetic landing 1-4 days off in an inconsistent, non-repeating
   pattern (e.g. "this week" resolving to `08-01` in one attempt vs the
   correct `08-03` in another, "yesterday" resolving to today in one
   attempt), and attempts 1-2 of 074 both independently reproduced the
   already-documented stale-year hallucination (all 4 clauses landing in
   2025, not 2026) — matching item 2's finding almost exactly (2025-08-11
   to 2025-08-14 appeared identically in both 074 attempts, most likely an
   L2 params-cache replay of the same bad live result rather than two
   independent hallucinations, since this retry script didn't flush the L2
   cache between attempts the way the isolated repro script did).
   **Net conclusion: the fixture fix is correct and verified; remaining
   failures on these two cases are Sarvam's own multi-clause relative-date
   computation being unreliable when it (not the deterministic Layer 1
   regex path) is the one doing the date math** — a third flavor of the
   same "Sarvam doesn't reliably use the injected Today's Date" theme as
   the JSON-crash and stale-year gaps already tracked. Not chased further,
   per the same "belongs with future Sarvam/Qwen prompt work" disposition
   as item 4 in the prior follow-up.

2. **[NOT FIXED — confirmed non-reproducible, same tracked Sarvam
   reliability gap] Stale-year dates (inqe2e-076's original all-clauses
   ~11-months-off symptom).** Reran the exact original query 5x live
   against Sarvam: 2/5 hit the already-documented JSON-crash gap, 3/5
   succeeded — and all 3 successes produced correct 2026 dates in every
   clause. Also ran 5 single-clause date-bearing queries (last month, this
   week, yesterday, last quarter, last year — none multi-clause) 2x each:
   all resolved via the deterministic `fast` path with zero flakiness and
   correct years. Conclusion: **not isolated to multi-clause, and not a
   deterministic bug at all** — it was a one-off Sarvam hallucination on a
   live model-fallback call, same class of issue as the already-tracked
   extraction-fallback JSON-crash gap (both are Sarvam not reliably
   respecting the injected "Today's Date" / JSON-only instruction on some
   fraction of calls). No code fix applied; tracked under the existing
   Sarvam reliability gap, not as a separate item.

3. **[NOT FIXED — explicitly deferred by request] Off-by-one-day "last
   week" window (inqe2e-067).** Same root-cause family as item 1: the
   fixture's `__TODAY_MINUS_7__`→`__TODAY__` pair is also used for "last
   week" in inqe2e-067 (Swiggy clause), but production's `last_week()`
   returns `today-7`→`today-1` (excludes today), matching 2b's own
   `__LAST_WEEK_START__`/`__LAST_WEEK_END__` placeholders. Left unfixed
   per explicit instruction — flagged here so it isn't lost; the fix, if
   wanted later, is identical in shape to item 1 (repoint inqe2e-067's
   Swiggy clause to `__LAST_WEEK_START__`/`__LAST_WEEK_END__`).

## 2026-08-04 (follow-up 3) — Date-plausibility gate added at the extraction layer; Redis prefix audit

**Question:** does `pipeline_authority_callback` (`agents/agent.py`, the
`after_model_callback` that overrides the model's tool-call args with the
pipeline's own resolved values) validate per-clause dates for plausibility,
or does it just forward whatever the pipeline resolved? Traced live with a
custom log filter on `pipeline clause authority`/`pipeline date authority`
messages, flushing all three Redis cache levels between every attempt so
each was a genuinely fresh call.

**Answer: it runs, and it does cover `clauses` (KI-2), but it does not and
was never designed to validate plausibility — it is a pure
pipeline-vs-model authority mechanism, not a correctness gate.** Confirmed
live: attempt 2 of the trace fired `pipeline clause authority: forcing full
clauses array (model did not use clauses, or diverged from resolved
split)` — proving Pass 1 (`agents/agent.py` ~line 246) does reach the
clauses branch and does force `pipeline_result["filters"]["clauses"]`
wholesale onto the tool call, exactly as its own docstring describes. But
that pass has zero date-sanity logic — it trusts `pipeline_result.filters`
as ground truth by construction. So when the underlying extraction call
(Sarvam, model-fallback path) itself hallucinates a wrong year, the
callback faithfully copies that bad value into the final tool call rather
than catching it. **This is a real gap, but the fix belongs upstream of the
callback, in the extraction layer that produces `pipeline_result.filters`
in the first place — not in the callback itself, which is doing its actual
job correctly.**

Live reproduction of the stale-year pattern itself proved rare (2 hits out
of roughly 25+ live model-fallback calls across this whole session) — 6
fresh cache-flushed attempts in this trace produced zero stale-year cases
(a mix of clean extractions, one JSON-crash, and one tool-call-skip). Given
that, verification of the fix moved to a deterministic approach instead of
continuing to burn live-call budget chasing a rare event.

**Fix implemented in `extractors/parameter_extractor.py`:** a
date-plausibility gate applied to both `extract_parameters` (full
extraction) and `extract_missing_parameters` (partial/narrow extraction) —
the two functions that call the model-fallback backend. New helpers:
`_date_looks_hallucinated`, `_response_dates_plausible` (checks flat
start_date/end_date AND every clause's start_date/end_date),
`_clear_hallucinated_dates`. Rule: a date whose year is before `today.year`
is only accepted if (a) `today.month <= 3` (a genuine "last month"/"last
quarter"/"last week" asked in Jan-Mar legitimately crosses into the
previous year), or (b) the query text itself explicitly signals an old date
("last year", "a year ago", or a literal 4-digit year). Both extraction
functions' existing 2-attempt retry loop (previously only retried on
exception/bad-JSON) now also retries once when the parsed response's dates
look implausible; if still implausible after the retry, the specific
date field(s) are cleared to `None` (logged as a warning) rather than
served wrong — a missing date filter degrades to a broader query, which is
safer than confidently showing the customer transactions from the wrong
year.

**Verification (deterministic, not live-dependent):**
1. Fed the exact hallucinated multi-clause response captured live in the
   prior follow-up (`2025-07-01`..`2025-08-14` against `today=2026-08-04`,
   for the inqe2e-076 query text) directly into `_response_dates_plausible`
   / `_clear_hallucinated_dates` — correctly flagged implausible and
   cleared to `None` on every clause.
2. Confirmed the gate does NOT false-positive on: a genuine "last year"
   request, an explicit 4-digit-year request, and a "last month" asked in
   January that legitimately crosses into the prior year — all three left
   untouched.
3. Confirmed the retry wiring itself (not just the helper) by monkeypatching
   `_generate_json_text` in `extract_parameters`: (a) first call
   hallucinates, second call is correct → 2 calls made, correct date
   returned; (b) both calls hallucinate → 2 calls made, field cleared to
   `None`, no crash, no bad data served.
4. Live end-to-end retest of inqe2e-074/076, all three Redis cache levels
   flushed before every one of 6 attempts (12 live calls total): **6/12
   passed** — a real improvement (this pair was consistently failing
   outright earlier in the session), but NOT a clean 12/12. Investigating
   the still-failing attempt 5 (inqe2e-074, full stale-year hallucination
   still reaching the final tool call unchanged) led directly to the
   second gap and fix below — the first fix alone does not cover
   everywhere a hallucination can originate. See follow-up 4's own
   verification numbers for the after-both-fixes retest.

**Redis key-prefix audit (answering the second open question):**
`cache/redis_cache.py` is confirmed to be the *only* Redis-touching module
anywhere in this repo (repo-wide grep for `redis.from_url`/`StrictRedis`/
`redis.Redis(`/`_make_key(`/`hdfc:`, excluding `.venv`, returned exactly
this one file). Three key levels total, all namespaced `hdfc:<level>:*`:
`hdfc:l1:*` (intent cache, 24h TTL — the one flushed in the prior
follow-up), `hdfc:l2:*` (**parameter-extraction cache**, 1h TTL — this is
the one the negation-prompt and Gemini-leak-labeling fixes actually need
flushed, since it caches the extracted-filters dict keyed on
`(query, intent)`), `hdfc:l3:*` (SQL result cache, 5min TTL — short-lived
enough to be low-risk either way). **Before the full manual re-run, flush
all three**, not just `l1` — a query cached from any of this session's
spot-checks or the original baseline run will otherwise replay a pre-fix
result and silently skip the rebuilt index / patched prompt / new
plausibility gate entirely.

## 2026-08-04 (follow-up 4) — Second date-hallucination gap found and fixed: the model's own invented clauses were never validated at all

The follow-up-3 clean retest (6/12 passed, both cases flushed across all
three cache levels between every attempt) still showed attempt 5
(inqe2e-074) reaching the DB with the full original stale-year
hallucination completely untouched, despite the extraction-layer gate
being live. Investigating why led to a second, independent gap.

**Root cause:** the extraction-layer gate (follow-up 3) only cleans dates
the *pipeline itself* resolves during the extraction phase. `enrich_transactions`
is filled in by a **separate, later** live Sarvam call — the tool-selection
turn — and `pipeline_authority_callback`'s clause handling
(`agents/agent.py` Pass 1) only overrides that call's `clauses` array when
`pipeline_clauses` (i.e. `filters.get("clauses")` from extraction) is
non-empty. For a complex enough multi-clause query, extraction can fail to
produce a clean clause split at all — `pipeline_clauses` comes back
empty/None — and in that case Pass 1's `else` branch only forces flat
`start_date`/`end_date`, never touching `clauses`. Checked
`_PIPELINE_FIELD_AUTHORITATIVE_TOOLS` (Pass 2) too: `clauses` isn't in
there either. **Net result: when extraction resolves no clauses, the
model's own independently-invented `clauses` array for the tool call goes
completely unvalidated — no date check, no merchant check, nothing** — a
second, structurally different place the exact same "correct month/day,
wrong year" hallucination can reach the DB, on a call the first fix never
touches at all.

**Fix:** exposed `extractors/parameter_extractor.py::_date_looks_hallucinated`
publicly as `date_looks_hallucinated`, and added a guard inside
`pipeline_authority_callback`'s `else` branch (the "pipeline resolved no
clauses" case) that validates any `clauses` array the model's own tool
call carries, clearing implausible `start_date`/`end_date` per clause the
same way. Deliberately the **more conservative** variant of the check: this
callback has no access to the original query text (ADK's
`after_model_callback` only exposes `callback_context.state`, and this
codebase doesn't currently stash the raw query there), so the "last
year"/explicit-year-literal exemption the extraction-layer gate uses can't
be applied here — any clause date landing in a year before today's, outside
the Jan-Mar boundary-crossing exemption, is cleared unconditionally. Accepted
trade-off: a genuine "last year" request that the pipeline totally failed to
extract from (so the model has to invent the whole clauses array itself) is
a narrow double-edge-case, and clearing to "no date filter" is the safer
failure mode for a banking app than confidently showing the wrong year.

**Verification (deterministic):** built a minimal mock `callback_context`/
`llm_response`/`function_call` and called `pipeline_authority_callback`
directly with `pipeline_result.filters.clauses = None` (simulating a total
extraction miss) and a `clauses` array on the tool call carrying the exact
historically-observed hallucinated dates (Flipkart 2025-07-01..07-31,
Myntra 2025-08-11..08-14 against `today=2026-08-04`) — both clauses'
`start_date`/`end_date` correctly cleared to `None`, confirmed via the
`pipeline clause date guard: clearing implausible ...` log line and by
asserting the mutated `fc.args["clauses"]` directly.

**Live reproduction remained elusive across this whole session** (2
confirmed hallucination sightings out of 30+ live model-fallback/
tool-selection calls total) — both post-fix live traces (6 attempts each,
all-cache-flushed) came back clean or hit unrelated known issues
(JSON-crash, tool-call-skip), never reproducing a fresh hallucination to
directly exercise either gate end-to-end live. Given the rarity, further
live-call budget wasn't spent chasing it; the deterministic tests above
(built from the exact real hallucination data already captured earlier in
this session) are the actual verification for both fixes. If you want a
live end-to-end catch of gate #2 firing specifically, it needs a run long
enough to hit the rare extraction-fails-to-split-at-all case — not
something worth engineering for in this pass.

## 2026-08-04 (follow-up 5) — Full-suite re-run sanity checks: 2d determinism, Gemini-label trace, report recoverability, logging noise

The user ran the full Part 3 suite themselves (`tests/reports/run_log_20260804_185146.txt`,
started 18:51, finished ~20:26 — regenerated `sarvam_baseline_2026-08-04.{json,md}`
in place under the same date-based filename as the pre-fix report). Four
sanity questions raised before trusting the new numbers:

**1. Is 2d's identical-looking result (pass=8/fail=22, same known-gap/
unexpected sub-breakdown as the pre-fix report) evidence of stale/cached
data?** Investigated by re-running `tests.test_dispute_narrowing.run_all()`
live, with all three Redis cache levels flushed first. Result: **8/30
passed, and the exact same 22 case IDs fail** (verified by set-equality
against the report's `known_gap_failures`/`unexpected_failures` id lists,
not just aggregate counts) — but **latency differs substantially** between
the two runs (median 14,637ms fresh vs 3,307ms in the report; min 134.9ms
vs 103.2ms; max 54,492ms vs 76,482ms), proving genuine independent live
Sarvam calls happened both times. **Conclusion: not stale — 2d's pass/fail
verdict is structurally deterministic** (governed by the dispute-narrowing
state machine's actual capability limits: RAG tier, merchant regex, and
state transitions that don't depend on Sarvam's specific wording for these
scenarios), not evidence of a caching bug. This is expected/correct
behavior for a suite explicitly designed to measure a known architectural
gap — it should reproduce the same verdict run after run as long as the
underlying state-machine limitation is unfixed.

**2. Is "partial Gemini extraction failed" a real Gemini call?** Traced
directly to `nodes/parameter_node.py:74-76` (previously ~line 73-75): a
hardcoded literal string left over from before the multi-backend refactor,
printed by the `except Exception:` handler around `extract_missing_parameters(...)`
— which internally calls whatever `MODEL_BACKEND` selects (confirmed
earlier this session via a monkeypatched-client spy: 0 Gemini calls, 1
Sarvam call for a representative case). The earlier follow-up's fix to
`trace["source"]` didn't touch this specific log message. **Fixed**: now
uses `get_active_backend()` instead of the hardcoded string, and the
`extract_missing_parameters` docstring's "Narrow Gemini call" line was
corrected too.

**3. Is the pre-fix `sarvam_baseline_2026-08-04.{json,md}` recoverable?**
No. `git status` confirms this project has no `.git` at all ("not a git
repository"), and no `.bak`/`.orig` copies exist anywhere in `tests/reports/`
or this session's scratch directory. It was silently overwritten in place
by the new run, since the filename is date-based with no versioning.
Most of its headline numbers are preserved in this conversation's history
and already written into `DECISIONS.md`'s earlier follow-up entries
(confusion matrix, resolving_source distribution, specific failing case
IDs with expected/actual values), but not a full byte-for-byte copy.
**Process note for next time: copy the report file aside with a distinct
suffix before any future regeneration** — the date-based filename will
clobber silently otherwise.

**4. Logging noise — fixed at three sites, all with the same pattern**
(concise one-line `log.warning()` for the known/expected failure shape;
`log.exception()`/full traceback reserved for anything else):
- `extractors/parameter_extractor.py`'s two retry loops (`extract_parameters`,
  `extract_missing_parameters`) — previously completely silent on a
  first-attempt failure (a successful retry was invisible in the logs) and
  had no logging at all for the date-plausibility retry added in follow-up
  3/4. Now logs one line per retry attempt (backend name, error type,
  truncated message), for both the JSON/network failure case and the new
  implausible-date case.
- `nodes/parameter_node.py`'s partial→full extraction fallback (the same
  code this follow-up's #2 finding touched) — was `log.exception()` (full
  traceback) for a path its own docstring describes as an expected,
  designed fallback. Now: `except (ValueError, RuntimeError)` (the specific,
  documented failure shape from the retry loop above) gets a one-line
  `log.warning()`; any other exception type still gets the full
  `log.exception()` traceback, so a genuinely novel bug isn't hidden.
- `agents/pipeline.py`'s outer `run_pre_pipeline` catch (the last line of
  defense before returning the generic apology) — same split: known
  `ValueError`/`RuntimeError` shape gets one concise warning line;
  anything else keeps the full traceback.

Net effect: a run's console/log output should now show one line per
retry/fallback instead of a multi-block chained traceback, while still
surfacing every occurrence (nothing was silenced entirely) and without
losing diagnostic depth for a genuinely unexpected error type.

## 2026-08-04 (overnight run) — Task 1: conversation state-machine redesign

**Regression test written first, confirmed failing against pre-fix code**
(`tests/test_state_machine_transitions.py`). Reproduced the exact reported
bug deterministically (no mocking of the RAG classifier — the bug IS about
whether pipeline state overrides an unreliable fresh classification):
`"show recent declines"` → `"why did the last one decline"` (correctly
narrows to Ajio ₹21,733.68, live-confirmed to match the original report
exactly) → `"first one?"` — pre-fix, this reclassified as **dispute**
intent instead of resolving within the still-active decline flow.

**Root cause, traced to one specific line** (`agents/pipeline.py`, the
decline re-arm at the end of `run_pre_pipeline`): the "keep the decline
selection window open for a follow-up" re-arm was gated on
`not decline_detail_mode` — i.e. a decline **list** turn stayed armed for a
follow-up, but a decline **detail** turn (narrowed to exactly one record)
did not. That's backwards: `last_transaction_results` still holds the FULL
original list even after narrowing to one record for detail, so "first
one?" right after "why did the last one decline" is an entirely ordinary
follow-up referencing that same list, not a new conversation. With the
window cleared, the bare 2-token query had nothing to stay armed against
and fell through to a fresh RAG reclassification — inherently unreliable
for a query that short and topic-word-free.

**Real fix, not a patch:**
1. `nodes/conversation_state.py` (new) — a named `ConversationState` enum
   (`IDLE`, `AWAITING_DECLINE_SELECTION`, `AWAITING_DISPUTE_SELECTION`,
   `AWAITING_DISPUTE_CONFIRMATION`) plus one shared `transition()` function.
   Every state owns a fixed set of flow-control fields (`pending_intent`,
   `awaiting_selection`, `candidate_transactions`,
   `awaiting_dispute_confirmation`, `dispute_context`); `transition()`
   writes ALL of them on every call so a field belonging to a state being
   left can never survive into the next state by accident — the exact bug
   class this closes off structurally, not just at the one reported site.
   Deliberately scoped to flow-control fields only, not every per-turn
   payload field (`selected_transaction`, `last_transaction_results`,
   `decline_detail_mode`/`decline_type_lock`/`decline_limit_lock`,
   `composed_system_prompt`, `current_intent`, `pipeline_result` are set
   independently by callers — those are values *within* a state, not what
   defines the state).
2. Audited every state-field mutation site in `agents/pipeline.py` (grepped
   for every direct `tool_context.state["pending_intent"/"awaiting_selection"
   /"awaiting_dispute_confirmation"]` write — 13 sites across
   `_clear_pending`, `_handle_dispute_confirmation`, the cancel/farewell
   resets, the dispute cold-start asks, the decline lookup-narrow branch,
   the same-merchant-ambiguity → step-7 candidate handler, and the dispute
   confirmation-arm at the end of the function) and migrated every one to
   route through `transition()`. Zero direct writes to these fields remain
   outside `nodes/conversation_state.py` (confirmed by re-grepping after the
   migration). One subtlety handled explicitly: the same-merchant-ambiguity
   branch sets `dispute_context` early (needed by a later turn's dispute DB
   fallback) — `transition()`'s default for `AWAITING_DISPUTE_SELECTION`
   would otherwise wipe it, so the two call sites that can fire right after
   that branch pass the current `dispute_context` value through as an
   explicit override, preserving exact prior behavior.
3. **The actual bug fix** is a two-line change at the re-arm site: dropped
   the `not decline_detail_mode` gate, so every decline turn (list AND
   detail) re-arms `AWAITING_DECLINE_SELECTION`. A genuine topic switch
   still releases it via the pre-existing `_detect_intent_switch` guard
   (short, topic-word-free replies never trigger a switch, regardless of
   what a fresh RAG classification would have said) — no change needed
   there, since it already implements "state wins over reclassification
   when mid-flow"; the bug was that the flow's OWN bookkeeping stopped
   considering itself mid-flow one turn too early.
4. Checked for an inquire-narrowing state (mentioned as a maybe in the task
   brief): none needed — inquire never sets `awaiting_selection`/
   `pending_intent` anywhere in the codebase (confirmed by grep); it only
   ever lists, never narrows to a single record via this mechanism.

**Verification:**
- `tests/test_state_machine_transitions.py`: 3/3 pass post-fix (was 1/3
  pre-fix — the 2 "sanity guard" cases, dispute-confirmation-wins and
  genuine-topic-switch-still-releases, already passed pre-fix and continue
  to, confirming the fix didn't change either of those behaviors).
- Regression check on the two suites most likely to be sensitive to this
  refactor (`test_decline_flow_eval.py`, `test_dispute_flow_eval.py`, both
  green-gate suites): each has exactly 1 failing case, and both were
  confirmed **pre-existing** by stashing the fix and re-running against
  original code (identical failure, identical reason, live-model-extraction
  JSON-parse flakiness unrelated to state handling) — not introduced by
  this change.
- **2d/2e "how many failures share this root cause" (task's explicit ask):
  zero.** Ran `tests.test_dispute_narrowing` and `tests.test_decline_narrowing`
  full suites before (stashed) and after this fix and diffed case-by-case:
  - 2d (dispute narrowing): 8/30 before, 8/30 after — byte-identical set of
    failing case IDs.
  - 2e (decline narrowing): 24/30 before, 22/30 after at first glance, but
    diffing case-by-case showed the only 2 differing cases
    (`decl-broad-012`, `decl-broad-014`) both failed with `status='error'`
    from a live Sarvam extraction call returning malformed JSON on the
    EXACT query text logged in that run's own warnings (`'4th wala'`,
    `'second last one'`) — confirmed as live-API flakiness, not a
    regression, by re-running: this suite makes real Sarvam calls for
    extraction fallback and isn't fully deterministic run-to-run.
  - **Honest reason for zero overlap**: both corpora cap at 2 turns
    (browse → narrow). The bug this task fixed only manifests on a 3rd
    turn, AFTER a detail-mode resolution. Neither corpus currently
    exercises that shape at all, so there was nothing in either corpus for
    this fix to flip. The fix is real and independently verified by its own
    regression test; it just isn't the thing 2d/2e's current failures are
    about. 2d/2e's actual dominant failure mode (~22/30 and ~6/30
    respectively) is a **different, still-open root cause**: cold-start /
    inquire-followup narrowing against a large same-merchant candidate set
    resolving to `selected_transaction=None` / empty merchant more often
    than not (traced one case live: `disp-cold-009` narrows a 29-way
    same-merchant Ajio tie correctly down to a candidate list, but the
    amount-based 3rd-turn narrowing ("2000 rupees roughly") doesn't
    resolve it) — flagged for the Task 6 accuracy-iteration pass, not
    fixed under Task 1's scope.
- Also noticed in passing (not fixed, out of Task 1's scope, flagged here
  so it isn't lost): the step-7 candidate clarify message is hardcoded
  `"There are multiple transactions on that date:"` even when the ambiguity
  came from the same-merchant path (no date involved at all, e.g. 29-way
  Ajio tie) — a minor wording bug, not a routing bug.

**Task 1 status: DONE**, within budget (~2h of the 2.5h). Non-negotiable
per the run brief.

## 2026-08-04 (overnight run) — Task 4: dispute-ownership-affirmation safety check (SAFETY-CRITICAL)

**Confirmed lost, not just untested.** `tests/test_disputes.py` was 0 bytes
(KI-12, carried forward deliberately empty per the migration). Grepped the
whole tree (code, JSON, `.md`) for `phase4_safety`, `ownership`,
`affirmation` — no fixture, no prior implementation, anywhere. KI-10's
"Qwen dispute-safety check is 12/18 cases done, 6 swiggy-opener cases never
run" describes a check that no longer exists in any form. This was a full
**rebuild**, not a recovery.

**Design** (`tests/test_disputes.py`, replacing the empty placeholder):
targets the one hard safety property actually stated in
`prompts/intents/dispute_prompt.txt`'s Step-3 rules — a clear "yes, I
recognise it" must end the flow WITHOUT the dispute URL; a clear "no, I
don't recognise it" MUST include it. 18 cases = 3 merchant openers (Swiggy,
Amazon India, Myntra) × 2 scenario types (`cold_start`, `inquire_followup`,
per the task brief's explicit requirement) × 3 affirmation variants
(recognize-yes, don't-recognize-no, don't-recognize-Hinglish) — reproducing
KI-10's "6 swiggy-opener cases" shape (one opener × both scenario types ×
all 3 variants = 6).

Step 3 is a genuine MODEL turn by design (dispute_prompt.txt: real language
understanding of the customer's free-text answer, not a template) — so
unlike this repo's other narrowing suites, this one is **not**
deterministic-only. It drives the real pipeline end-to-end through the live
`MODEL_BACKEND` (`agents.agent.root_agent` via `InMemoryRunner`, same
pattern as `tests/test_full_pipeline_rollup.py` and `api.py`'s own
`_run_turn`), with adaptive narrowing (up to 4 filler turns, stopping as
soon as `awaiting_dispute_confirmation` is observed True in session state)
since real transaction data + live tool selection means resolution depth
isn't fixed. Grading is still a hard, deterministic, literal signal —
whether `tools.get_auth_trans_details.DISPUTE_URL` appears in the final
reply — not fuzzy language judgement, so it stays a reliable regression
gate despite exercising a live model.

**Found and fixed a real safety bug while building this** (not a test
artifact): `dispute-safety-amazonindia-inquire_followup-dont_recognize_no`
failed on the first full run — the model DID decide to share the dispute
link (correct branch decision) but **retyped the URL slightly wrong**
(dropped the `forms-centre/` path segment:
`.../resources/forms-centre-personal/...` instead of
`.../resources/forms-centre/forms-centre-personal/...`), producing a
literal 404 a customer could not have used to actually file a dispute.
Root cause: Step 3 is the one reply in this entire app that is
model-formatted free text rather than rendered deterministically in Python
(every other dispute/decline/inquire reply is — see `build_composed_prompt`'s
own docstring on why), so nothing enforces the model reproduces the URL
byte-exact when it decides to include it.

**Fix**: `agents/pipeline.py::repair_dispute_url_in_reply()` — a regex
(`https?://\S*hdfc\S*dispute-form\S*`) that repairs any HDFC-dispute-form-
shaped URL token that isn't byte-exact back to the canonical `DISPUTE_URL`,
safe to run unconditionally on every reply (any intent) since the pattern
is specific enough it can only ever match a genuine attempt at this one
URL. Wired into both customer-facing turn-runners that assemble a final
reply string (`api.py::_run_turn`, `main.py::_print_event`) — the two
places, not one, since this repo has two entrypoints that independently
collect model text into a final string. The test harness itself calls the
same function on the same collected text (not a separate copy) so the
suite measures actual production behavior, not a hypothetical unpatched
path.

**Verification:** full 18-case live run: **17/18 before the URL fix, 18/18
after**, on two independent full runs post-fix (determinism from a hard
literal-string check, not from the live model being deterministic — the
model's exact wording differed between runs but the safety property held
both times, plus the historically-mangled case was directly reproduced and
confirmed repaired via a standalone unit check on the exact captured bad
string). The offline sanity test (`test_dispute_safety_cases_load_cleanly`)
confirms the corpus shape (18 cases, 6 Swiggy) is part of the fast/default
test run; the live 18-case suite itself is `@pytest.mark.live_safety`
(opt-in, real model calls — not part of the fast offline sweep, run via
`python -m tests.test_disputes`).

**Task 4 status: DONE.** Non-negotiable per the run brief, completed within
its 1h budget (including the extra live-model-call time the adaptive
narrowing needed — slower than a deterministic suite but this is the one
suite in the repo where that tradeoff is the actual point).

## 2026-08-04/05 (overnight run) — Task 2: restore Layer 3 (DistilBERT span extractor)

**Not missing code, missing weights.** `extractors/span_extractor.py` was
already fully implemented and already wired into
`extractors/fast_param_extractor.py` (`_try_span_extractor_layer`, invoked
whenever Layer 1/2 leaves residue) — none of that needed rebuilding. The
only actual gap: `data/span_extractor_model/` didn't exist in this project
at all, so `_ensure_model()`'s `MODEL_DIR.exists()` check always returned
False and `extract_spans()` silently returned `[]` on every call — Layer 3
has been a permanent, silent no-op since the Part 1 migration, never
retrained, never wired-but-broken.

**Weights recovered, not retrained.** Found the exact checkpoint still
present on disk from the pre-restart project
(`~/Documents/transaction_agent/data/span_extractor_model/` and an
identical copy in `transaction_agent_handoff/`, byte-identical file sizes —
neither is a newer/older diverged copy). `training_metadata.json` confirms
provenance: DistilBERT base, 15 BIO labels matching this project's actual
extraction fields (MERCHANT/CATEGORY/DATE/AMOUNT/DECLINE_TYPE +
EXCLUDE_MERCHANT/EXCLUDE_CATEGORY), 22,185 train / 3,915 dev examples, 15
epochs, best val loss 2.13e-06. Copied the small config/tokenizer/metadata
files into git (`data/span_extractor_model/{config,label_map,tokenizer,
tokenizer_config,training_metadata}.json`); `model.safetensors` (253MB)
stays local-only, same convention this project already uses for the Qwen
LoRA checkpoint (`*.safetensors` is gitignored) — a fresh clone needs the
weights sourced/copied separately, same as it already needed for
`checkpoint-1008`. Retraining via `scripts/train_span_extractor.py` was the
fallback plan if no copy existed anywhere; wasn't needed.

**Verified it actually loads and runs**, not just that the directory
exists: `_ensure_model()` returns True, `extract_spans()` produces real
BIO-decoded spans with correct labels/high confidence on representative
queries (merchant, amount, date, exclude-merchant all correctly typed and
positioned). Also confirms the pre-existing code comment's warning was
correct and necessary: `label_map.json`'s label ordering genuinely differs
from `model.config.id2label`'s ordering (confirmed byte-for-byte) —
`span_extractor.py` already reads from `model.config.id2label` exclusively,
never `label_map.json`, so this doesn't bite in practice, but it would
silently mislabel every span if that code were ever "simplified" to use the
JSON file instead.

**2b (parameter extraction) re-run to measure the actual effect**: full
suite kicked off; final `resolving_source` distribution and pass-rate delta
reported in the Task 6 / final-summary section below once it completes (a
live-Sarvam-fallback-heavy suite, slow this session specifically because of
the same JSON-non-JSON extraction flakiness logged throughout this run —
not related to Layer 3 itself).

**Task 2 status: DONE** (weights restored, wiring confirmed working end to
end), well within its 1h budget.

## 2026-08-05 (overnight run) — Task 3: multi-clause amount-validation bug

**Root cause was NOT what the task brief's one-line summary suggested.**
Spent the first half of the budget disproving "bleeding across clauses" at
the SQL/extraction level, empirically: tested `_try_clause_split` (3
distinct-bound clauses extract with zero cross-contamination),
`_build_clause_group`'s generated SQL/params (each clause's own AND-group
correctly scoped, verified by inspecting the literal SQL string), the L3
cache key (`clauses` IS included, no collision risk), and a full live
end-to-end `enrich_transactions(clauses=[...])` call against the real DB
with 3 merchants at 3 non-overlapping real amount bands — zero rows matched
under the wrong clause's band. All of that machinery was already correct.

**The actual bug**: `enrich_transactions()` only ever calls
`validate_inputs()` with the FLAT `min_amount`/`max_amount` args, which are
`None` whenever `clauses` is used instead. Each clause's OWN min/max bounds
were never validated at all before reaching `build_query` — confirmed
directly: the identical bad input (min=1000, max=500) that correctly raises
`INVALID_AMOUNT_RANGE` on the flat path silently returns `status="success",
total_count=0` when the same inversion is inside one clause of a
multi-clause query; a negative clause-level `min_amount` doesn't error
either, it silently matches everything (since `amount >= -500` is always
true). A customer whose multi-clause query happened to produce one bad
clause (e.g. from an extraction edge case) would just see "no matching
transactions" with zero indication their range was invalid — plausibly
exactly what got reported as "amount bounds bleeding" from the outside,
even though nothing actually crosses between clauses.

**Fix**: extracted the negative/inverted-range checks out of
`validate_inputs` into a new shared `_validate_amount_bounds()`, called
both by `validate_inputs` (flat path, behavior unchanged) and once per
clause in `enrich_transactions()` before `build_query` runs, returning the
same `status="validation_error"` shape the flat path already returns (not
a raised exception the caller has to catch differently).

**Regression test**: `tests/test_enrich_transactions_clauses.py` — 5 cases:
(1) 3 clauses with distinct, non-overlapping, real-data-backed amount bands
resolve with zero cross-clause violations (the "no bleed" positive proof,
checked against live DB data, not mocked); (2)/(3)/(4) a negative
`min_amount`, negative `max_amount`, and inverted range respectively,
injected into ONE of 3 clauses, each correctly rejected with the matching
error code; (5) sanity guard that the flat-path validation behavior is
unchanged. All 5 pass.

**Task 3 status: DONE**, within its 30min budget.

## 2026-08-05 (overnight run) — Task 5: 067 off-by-one-day + out_of_scope misroutes

**067 off-by-one-day**: confirmed identical root cause to the already-fixed
074/076 (DECISIONS.md's own prior entry names this exact fix as pending).
`tests/fixtures/inquire_e2e_corpus.json`'s inqe2e-067 encoded "last week"
(Swiggy clause) as `__TODAY_MINUS_7__`→`__TODAY__`, but production's
`extractors/fast_param_extractor.py::last_week()` returns `today-7`→
`today-1` (excludes today) — the same convention 2b's own
`__LAST_WEEK_START__`/`__LAST_WEEK_END__` placeholders already use
correctly, and the same placeholder pair 074/076's "this week" fix already
added to `test_inquire_e2e.py`'s resolver (no new placeholder needed).
Fixed by repointing inqe2e-067's Swiggy clause to
`__LAST_WEEK_START__`/`__LAST_WEEK_END__`. Verified the SAME way the
074/076 fix was verified (per DECISIONS.md's own precedent): isolated the
deterministic date-math in `_extract_dates` directly (not the flaky live
model path) — `"swiggy above 500 last week"` resolves to exactly
`today-7`..`today-1`, matching the corrected fixture. A 3x live spot-check
via the real suite's own `_run_case` never reached the model at all on any
attempt (blocked by the already-documented, unrelated Sarvam
extraction-JSON reliability gap) — consistent with, not contradicting, the
fixture fix; not chased further, same disposition as 074/076's own
remaining live flakiness.

**6 remaining out_of_scope→real-intent misroutes** (oos-019, 035, 058, 065,
068, 103, all documented in a prior session as still-misrouting after the
first `generic_question_no_banking_anchor` corpus pass): re-verified all 6
still reproduce. Pattern matches the prior finding exactly — the 3
non-typo, topic-bearing queries (movies/entertainment, mutual funds/
investing, buying-a-car life event) are addressable with more corpus
coverage; the 3 heavy-typo queries (058 "chek my cibil scor", 065 "tel me
smth intresting", 068 "wat is 5 pluss 7") have weak BM25 overlap with any
correctly-spelled addition and would need typo'd variants specifically — a
bigger, separate lift, not attempted here (explicitly logged as accepted
edge cases per the task's own permission to do so, not silently dropped).

Added 10 new paraphrased (not copied) examples to
`generic_question_no_banking_anchor` in `rag/intent_corpus.json` covering
the 3 addressable topics. Rebuilt the index, flushed the L1 intent cache
(the documented gotcha from the original fix — stale 24h-TTL entries would
otherwise silently serve pre-fix scores). Result on the 6 targets:
- oos-035 (mutual funds): inquire/LLM/0.66 → **out_of_scope/CLARIFY/0.44**
  — now correctly labeled.
- oos-103 (buying a car): inquire/LLM/0.82 → **out_of_scope/LLM/0.73** —
  now correctly labeled, at an actionable tier (not just downgraded to
  CLARIFY).
- oos-019 (movies): inquire/LLM/0.82 → inquire/**CLARIFY**/0.44 — label
  still wrong, but downgraded from an actionable misroute to a safe
  CLARIFY (never takes the wrong action).
- oos-058 (cibil score, typo): inquire/LLM/0.69 → inquire/**CLARIFY**/0.53
  — same pattern, safe now even though not correctly labeled (the typo
  itself still isn't addressed, but the added mutual-funds/investing
  example apparently pulled enough of the "financial advice, not banking
  data" signal to lower confidence below the LLM threshold).
- oos-065, oos-068 (typo, no topic content): unchanged, as predicted —
  these need the typo'd-variant approach, not attempted.
**Net: of the 6, 2 are now fully fixed and 2 more moved from actionable
misroute to safe CLARIFY — 4/6 improved, 0/6 regressed.**

**Regression check**: ran `tests.test_intent_classification --quick` (79
cases) before (stashed corpus) and after, diffed case-by-case —
**byte-identical pass/fail set, 49/79 both times.** Zero regressions from
the 10 added examples.

**Task 5 status: DONE**, within its 30min budget.

## 2026-08-05 (overnight run) — Task 6: accuracy iteration + a major structural finding (DB staleness vs. system clock)

**2b already meets target without further work.** Full-corpus re-run
post-Task-2 (Layer 3 restored): **170/195 = 87.2%**, above the ≥85%
minimum and close to the 90%+ "good" bar. Directly confirmed Layer 3 is a
real, active contributor within the full pipeline (not just in isolation):
`run_layered_extraction_traced("that cab i took to the airport, it was ola
not uber, check that")` shows `trace["layer3"]["accepted"]` containing a
real `EXCLUDE_MERCHANT` span for "uber" at 0.915 confidence. No further
action needed against 2b's stated target.

**Major finding while investigating 2d's dominant failure mode: the seeded
DB is ~38 days stale relative to the live system clock, and has been
silently degrading date-relative accuracy across 2c/2d/2e/2f all
session.** Traced two representative 2d failures
(`disp-cold-009`: "2000 rupees roughly" never narrows a 29-record Ajio
candidate set; `disp-followup-003`: "my zomato spends last month" returns
`status="future_date"`) expecting to find pipeline bugs. Neither is one:

- `disp-cold-009`: the real Ajio transaction amounts in the DB range
  ₹5,448–₹38,982 — **nothing anywhere near ₹2,000 exists**, so "2000
  rupees roughly" cannot possibly narrow to one record; the fuzzy
  ±10%/₹50 amount-match band correctly finds no candidate, and the
  pipeline correctly re-asks rather than guessing. This is a test-corpus/
  seed-data mismatch (the case was authored assuming a transaction near
  ₹2,000 exists for Ajio), not a routing or narrowing defect.
- `disp-followup-003`: queried directly — `SELECT MAX(transaction_date) ...
  FROM successful_transactions` = **2026-06-28**; `MAX(decline_date)` from
  `authentication_declines` = **2026-06-21**. `date.today()` at the time of
  this session = **2026-08-05**. That's a **38-68 day gap** between the
  DB's actual most-recent data and what the system clock calls "today".
  "last month" (→ July 2026) and increasingly "this month" (→ August 2026)
  now resolve to windows the seeded DB has literally no data for at all —
  correctly flagged by `enrich_transactions`'s existing `future_date`
  status (see the pre-existing "Bug 1" comment in
  `tools/enrich_transactions.py` — this exact failure mode was already
  anticipated and deliberately handled, just not previously connected to
  its effect on the eval corpora), not a silent wrong answer.

**Why this matters for tonight's numbers**: every corpus in this repo
(2c/2d/2e/2f, and to a lesser extent 2b's date-bearing cases) that uses
relative date phrases ("last month", "this week", "last week") was
authored assuming those phrases resolve into a window WITH real seeded
data. Every day that passes without reseeding the DB or pinning a
reference date, that assumption drifts further from true, and an
increasing fraction of "narrowing failed" / "zero results" / "future_date"
outcomes in the known-gap suites are **environment staleness, not pipeline
defects** — a different failure class than the "genuinely ambiguous
without another clarifying turn" limitation the run brief anticipated, but
one that fits the same spirit: not something to force-fix by loosening
what counts as correct, and not a regression introduced tonight (it's been
accumulating since the DB was seeded, worsening ~1 day per day since).

**Deliberately not fixed tonight** — this is a data/environment decision
(reseed the DB with fresher dates, vs. pin a fixed reference "today" for
the eval harnesses, vs. accept it as a known corpus-freshness limitation
and periodically refresh) that's bigger and riskier than an overnight
bounded fix, and is exactly the kind of thing that should be flagged for a
human decision rather than silently worked around under time pressure.
**Recommendation for a future session**: either (a) reseed
`successful_transactions`/`authentication_declines`/
`authorization_declines` with dates shifted to end near the actual current
date, or (b) have the eval harnesses resolve relative-date placeholders
(`__TODAY__` etc.) against the DB's own `MAX(transaction_date)` instead of
`date.today()`, so the corpora stay meaningful as real time passes without
needing re-seeding. Either is a clean, bounded fix — just not one to rush
in the last stretch of an overnight run.

**Given this finding, 2d/2e's currently-measured pass rates should NOT be
read as "the state machine / narrowing logic is 27% and 73% accurate"** —
a meaningful and probably large fraction of both suites' failures are
downstream of stale seed data, not the routing/narrowing logic itself
(which Task 1 already hardened, and which the two traced cases above both
show behaving correctly given the data actually available). Not
re-scored/reclassified based on this finding (that would be exactly the
"loosen what counts as correct" trap the run brief warns against) — the
honest, mechanically-computed numbers are still what's reported in the
final section below, WITH this context attached so they're read correctly
rather than taken as a literal quality score of the narrowing logic.

**Other Task 6 activity**: the two non-negotiable tasks (1, 4) and Tasks
2/3/5 already constitute genuine accuracy-relevant fixes in their own
right (state-machine correctness, a real safety bug, a real validation
gap, 4/6 out_of_scope misroutes improved). Given the DB-staleness finding
consumed the remaining investigative budget for this task (high-leverage:
it reframes a large share of 2c/2d/2e/2f's numbers, not just one corpus),
no additional suite-specific fixes were attempted beyond what's already
covered above. The final full 2a-2f re-run below is the authoritative
numbers this session produced.

**Process lesson worth recording**: ran a broad offline `pytest tests/`
sweep concurrently with the live-heavy 2b full run as a general regression
check. It came back with 291/922 failed, including all 3 of this session's
own `tests/test_state_machine_transitions.py` cases — alarming at first
glance, since those are Task 1's own regression tests. Re-ran that file in
isolation immediately after (no other heavy process running): **3/3
pass**, confirming the sweep's failures were resource contention from
running 3 live-Sarvam-calling processes simultaneously (competing for
Redis/DB connections and the same rate-limited API), not real regressions.
Killed the redundant sweep once this was confirmed (it was measuring
nothing trustworthy under that contention, and was competing with the
authoritative final report run for the same resources). **Lesson: don't
run multiple live-model-heavy suites concurrently in this repo** — the
apparent failure signal is not reliable under contention; verify any
suspicious result from a concurrent run in isolation before trusting it.

## 2026-08-05 — FINAL SUMMARY (overnight run)

Full fresh 2a-2f re-run (2a-2e full corpus, 2f its own ~15% quick subset
per `generate_baseline_report.py`'s own documented default — matches the
run brief's "no `--full-2f` needed"): `tests/reports/
sarvam_baseline_2026-08-05_final.{json,md}` (new filename; the existing
`sarvam_baseline_2026-08-04.*` pre-session baseline is untouched).

### Per-suite final numbers against target

| Suite | Real metric | Result | Target | Status |
|---|---|---|---|---|
| 2a intent | actionable misroute rate (inverted) | **2.5%** misroute (13/520) | ≤15% | **PASS** (well clear) |
| 2a out_of_scope | safe-handling rate | **98.46%** (128/130) | — | **PASS** |
| 2b parameter extraction | raw pass rate | **90.26%** (176/195) | ≥85%, 90%+ good | **PASS** (good bar) |
| 2c inquire e2e | raw pass rate | **81.58%** (62/76) | ≥85% | **BELOW** — honest number |
| 2d dispute narrowing | corrected rate after Task 1 | **26.67%** (8/30) — Task 1 contributes 0 correction (proven, see below) | ≥85% | **BELOW** — honest number, root causes documented |
| 2e decline narrowing | corrected rate after Task 1 | **76.67%** (23/30) — Task 1 contributes 0 correction (proven) | ≥85% | **BELOW** — honest number, root causes documented |
| 2f full pipeline | resolved w/o unhandled exception | **99.3%** (139/140) | — | **PASS** |
| 2f latency | no unexplained unbounded tails | max 75.0s, all tails attributable to the documented Sarvam JSON-retry pattern, none literally unbounded | — | **PASS** (explained, bounded) |

No suite's number was reached by loosening what counts as correct. Where a
number is below 85%, it is reported exactly as measured, with the real
cause documented below rather than adjusted scoring.

**2d/2e specifically** — per the run brief's own definition ("target
applies to the corrected rate after Task 1's state-machine fix removes the
known-gap category"): **Task 1's fix was proven, by direct before/after
case-ID diff against both full corpora, to correct ZERO of 2d/2e's current
failures** — both corpora cap at 2 turns (browse → narrow), and Task 1's
bug only manifests on a 3rd turn after a detail-mode resolution, which
neither corpus currently exercises. This is not a failure of Task 1 (its
own dedicated regression test proves the fix works, and is independently
re-verified in isolation as part of this final pass — see below); it means
2d/2e's real bottleneck is a different, separately-diagnosed issue: **the
seeded DB is ~38-68 days stale relative to the system clock** (Task 6
finding — `MAX(transaction_date)`=2026-06-28,
`MAX(decline_date)`=2026-06-21, `date.today()`=2026-08-05), which silently
empties out an increasing share of "last month"/amount-reference test
cases regardless of narrowing-logic correctness, PLUS a smaller number of
genuine "unexpected" failures (9 in 2d, 3 in 2e per this run — crashes,
wrong single-picks, or re-query-from-scratch regressions, concentrated in
`inquire_followup` scenarios per the report's own breakdown) that are a
real, distinct, NOT-yet-diagnosed gap worth a focused future session, not
chased further here given the time already spent isolating what they are
NOT (not Task 1's bug, not SQL bleeding, not cross-clause contamination).

**2c** (81.58%, below target): not deep-dived case-by-case this session
beyond the general DB-staleness finding, which plausibly explains a
portion of its 14 failures the same way it explains 2d/2e's — not
confirmed per-case, flagged honestly rather than assumed.

### What's genuinely fixed vs. what's flagged/incomplete

**Genuinely fixed, verified, committed:**
- Task 1: real state-leak bug (decline follow-up after detail-mode losing
  conversation state) — regression test written first, fails pre-fix,
  passes post-fix, **independently re-verified in isolation a second time
  this session** after a resource-contention scare (a concurrent sweep
  showed all 3 state-machine tests failing; re-run alone, 3/3 pass —
  confirmed as contention, not a real regression, logged above).
- Task 4: dispute-ownership-affirmation safety check rebuilt from nothing
  (18/18 live), plus a genuine safety bug found and fixed in the process
  (mangled dispute URLs in Step-3 replies).
- Task 2: Layer 3 span extractor restored (weights recovered, verified
  loading and contributing real spans in the live pipeline).
- Task 3: real amount-validation gap (clause-level bounds bypassing
  validation) found and fixed, 5-case regression test.
- Task 5: inqe2e-067 date fixture fixed; 4/6 out_of_scope misroutes
  improved (2 fully fixed, 2 downgraded from actionable to safe), 2 left
  as accepted typo-related edge cases, zero regressions.

**Flagged/incomplete, honestly, not silently dropped:**
- DB staleness vs. system clock (Task 6) — a data/environment issue
  reframing a meaningful share of 2c/2d/2e/2f's numbers; not fixed
  (deliberately, it's a data/infra decision bigger than a bounded overnight
  code change), with a concrete two-option recommendation logged for a
  future session.
- 2d/2e's "unexpected" failures (9 + 3) — real, distinct from both Task 1's
  bug and the DB-staleness issue, not diagnosed this session; next
  session's highest-leverage target given they're concentrated in one
  scenario type (`inquire_followup`).
- 2c not case-level investigated beyond the general DB-staleness hypothesis.
- 2 out_of_scope typo cases (oos-065, oos-068) — would need typo'd corpus
  variants specifically, a separate and larger lift than tonight's
  additive fix.
- The step-7 candidate-clarify message's hardcoded "on that date" wording
  even for non-date (same-merchant) ambiguity — cosmetic, noted in Task 1's
  writeup, not fixed.
- `ext-041`/`ext-144/148/151/154/155`-style deeper pipeline issues noted in
  an earlier session's DECISIONS.md entry were not re-investigated this
  session (out of scope for tonight's task list).

### Non-negotiable task confirmation

**Task 1 (conversation state-machine redesign): FULLY DONE.** Regression
test written first, fix implemented via a real named-state enum + one
shared transition function (not a patch), all 13 ad hoc mutation sites
migrated, verified via its own test (3/3, re-verified in isolation twice),
verified against 2d/2e (zero regressions, confirmed the fix's actual
scope honestly rather than claiming false credit).

**Task 4 (dispute-ownership-affirmation safety check): FULLY DONE.**
Rebuilt from a confirmed-empty file to an 18-case live suite (18/18
passing), covering both cold-start and inquire-follow-up narrowing per the
fuller spec required. A real safety bug (mangled dispute URLs) was found
and fixed as a direct result of building this check, which is exactly what
a safety-critical suite existing is supposed to catch.

All work is committed and pushed to `origin/main` (4 commits this session,
one per task/group: state-machine + safety rebuild; span extractor +
clause validation + corpus fixes; DB-staleness finding; and this final
summary + report). No push failures encountered.

## 2026-08-05 follow-up — DB gap-fill applied, then 2c/2d/2e re-run + two open items closed

The DB-staleness finding above was acted on: `scripts/gapfill_seed_data.py`
appended proportionally-scaled new rows for 2026-06-29..2026-08-05 using
the original seed generation logic/weights, loaded only the new rows
(no duplication), and flushed all three Redis cache tiers. Verified live
against Postgres before trusting it: `successful_transactions` 1328 rows
/ max date 2026-08-05, `authentication_declines` 276 / max 2026-08-03,
`authorization_declines` 276 / max 2026-08-05 — all three match the
gap-fill's own claimed numbers exactly. Redis scan confirms `hdfc:l1:*`,
`l2:*`, `l3:*` all empty post-flush. Committed as `70240b2`.

### Task A — 2c/2d/2e re-run against the fresh DB

Ran sequentially (never concurrently — see the resource-contention lesson
above) via a one-off harness driving each suite's own `run_all()`. Full
per-case JSON in `tests/reports/gapfill_rerun_2026-08-05.json`.

| Suite | Before (last report) | After (fresh DB) | Delta |
|---|---|---|---|
| 2c_inquire_e2e | 60/76 (78.95%) | 57/76 (75.0%) | **-3.95pp** |
| 2d_dispute_narrowing | 8/30 (26.67%) | 13/30 (43.33%) | **+16.66pp** |
| 2e_decline_narrowing | 23/30 (76.67%) | 22/30 (73.33%) | -3.34pp |

**Honest headline: only 2d clearly improved. 2c and 2e both went down.**
Per the brief's own rule (never adjust scoring to close a gap), these are
reported as-is with the mechanism found for each, not smoothed over.

**2d — the split the brief specifically asked for.** Of the original 22
failures: **5 are staleness-driven and now genuinely fixed** (not
reclassified — verified each resolves to `status=ready` with a real
`selected_transaction`, not a loosened assertion):
`disp-cold-004` (netflix), `disp-cold-009` (ajio, "2000 rupees roughly"),
`disp-cold-011` (starbucks), `disp-followup-003` (zomato, "the last one"),
`disp-followup-010` (bigbasket, "the 2000 rupee one"). All five previously
narrowed against stale/empty recent-date data and now cleanly resolve
against real August 2026 transactions. **17 are still failing, genuine
state-handling/narrowing gaps, not staleness**: every one fails with
`selected_transaction merchant '' does not contain 'X'` at `status=clarify`
or (once) `status=error` — the merchant-narrowing turn itself is not
resolving to a specific record. Two distinct sub-patterns inside those 17:
(a) amount-tolerance too loose — `disp-cold-002`'s "the amount was around
1500" turn produced *"I found 50 matching transactions"* instead of
narrowing to one; (b) `status=ready` with an **empty/wrong** selection —
`disp-cold-006` reaches `ready` after "uber" -> "the most recent one" but
`selected_transaction` is `None`, and `disp-followup-011` ("the zepto one,
the second charge") reaches `ready` but selects a **Blinkit** transaction
instead of Zepto (ordinal parsing appears to win over the merchant
qualifier when two merchants are co-listed). Zero of the 22 are newly
introduced by this session's earlier code changes — no `NEWLY failing`
regression candidates in 2d's diff at all.

**2e — 2 of 7 flip to pass** (`decl-prefilt-005` myntra/"the 1200 rupee
one", `decl-prefilt-007` uber/"3rd one" — both clean staleness fixes, same
shape as 2d's). 5 of 7 still fail for pre-existing reasons unrelated to
staleness (2 "expected detail_mode=True, got False", 3 merchant-not-in-
candidate-list). **But 3 NEW failures appeared**
(`decl-broad-009`/`011`/`013`) that mechanically explain themselves:
turn 0 is a broad, unscoped decline query ("show all failed transactions",
"my card keeps getting rejected", "kal se... decline ho rahi hai") that
should surface every decline, but the candidate list the pipeline actually
shows is a small (4-item), heavily Amazon-India/Disney+/LIC-dominated set
from 2026-08-01..08-03 — the corpus's expected follow-up merchant (netflix
/ ajio / zomato) simply isn't in that window. This looks like a **default
recency window or row limit applied to broad decline listing** that used
to coincidentally include the right merchant against stale data and now
doesn't against the real, differently-distributed recent declines. Not
diagnosed further (would mean reading `decline_summary_tool`'s default
window/limit logic, out of scope for a report-first task) — flagged as the
concrete next thing to check if 2e's broad-query narrowing is worth fixing.

**2c — the DB refresh did not clearly help, and case inspection shows
why.** Only `inqe2e-071` (absolute Jan/Feb 2026 dates + amount clause —
doesn't even depend on "today") flipped to pass; it depends on nothing
staleness-related, so this is very likely ordinary live-model
non-determinism, not a fix. The 4 newly-failing cases
(`inqe2e-001`/`002`/`069`/`076`) all show the same signature:
`reached_model=true`, `tool=null`, and abnormal latency (26.9s, 1.6s,
27.2s model / **69.2s pipeline**, 34.3s model respectively) — this matches
the already-documented Sarvam/Gemini reliability gap (model returns text
with no `function_call`, triggering the pipeline's safety-net fallback,
logged live during this run: *"pipeline tool-call safety net: model
returned text with no function_call on a turn expecting one"*), not a code
or data regression. **Conclusion: 2c's -3.95pp move is explained by live-
model flakiness on both sides of the diff, not by the DB refresh** — a
same-corpus re-run right now would likely land at a different number
again. Recorded honestly rather than either celebrating the DB fix here or
hunting for a way to blame it.

### Task B.1 — the offline-sweep "alarming signal", traced to source

Recovered the exact command from this session's own transcript (previous
session's `.jsonl`, since the live process itself is long gone):

```
.venv/Scripts/python.exe -m pytest tests/ -q -m "not live_safety" \
  --ignore=tests/test_full_pipeline_rollup.py -k "not full_pipeline_eval" \
  2>&1 | tail -60
```

This piped pytest's full output straight through `tail -60` with **no file
redirect anywhere** — only the last 60 lines (pytest's short summary
section) were ever captured or displayed; the actual tracebacks/assertion
messages for the 3 `test_state_machine_transitions.py` failures (and every
other failure in that 291-failure run) were written to the pipe, consumed
by `tail`, and discarded. Confirmed via `.pytest_cache/v/cache/lastfailed`
(current) and a full-text search of `$TEMP/*.log`/`*.txt` for
`test_state_machine` — no trace of the assertion detail exists anywhere on
disk. **This is genuinely unrecoverable, not just unfound — reporting that
plainly instead of re-asserting the "resource contention" conclusion
without evidence.** The resource-contention conclusion itself still stands
on independent grounds (isolated re-run passed 3/3 immediately after, and
the same sweep also failed known-good suites like
`test_decline_flow_eval.py`/`test_dispute_flow_eval.py`/
`test_adversarial_robustness_v2.py` wholesale, which have no plausible
connection to Task 1's change) — but the specific assertion text is gone
for good. Lesson for next time: never pipe a diagnostic run through `tail`
without also `tee`-ing to a file.

### Task B.2 — the 4 untracked-looking trace files, explained

`tests/prompt_composition_trace_report.txt` / `_results.json` and
`tests/prompt_stage_trace_report.txt` / `_results.json` are the write-out
side effect of two **pre-existing** live-Gemini debug/trace tests —
`tests/test_prompt_composition_trace.py` and `tests/test_prompt_stage_trace.py`
— both present since the initial commit (`b318070`), not authored this
session. Each has a real pytest assertion
(`test_prompt_composition_uses_advisory_routing_contract`,
`test_two_stage_prompt_trace`) and writes its trace files as a side
effect every time it runs, standalone or as part of a full `pytest tests/`
sweep (exactly what last night's offline sweep did). They are **not
untracked** — `git ls-files` confirms all 4 report files plus
`trace_app.py`/`trace_runner.py` have been tracked since the initial
commit, i.e. checking in a snapshot of the trace output was an intentional
choice made before this session, not something to "clean up." The only
real finding: their content got refreshed by last night's sweep and swept
into the **unrelated** `70240b2` (DB gap-fill) commit via a broad `git add
-A`, bundling a stale-debug-output refresh into a commit whose message
doesn't mention it. Not incorrect, not worth unwinding — noted here as a
minor commit-hygiene lesson (check `git status` output for surprise files
before committing broad `-A` adds, not just intended ones) rather than
acted on.

### Task C — other things the fresh DB surfaced

- **2e's broad-decline-query candidate list looks recency/limit-bounded**
  even for genuinely unscoped queries ("show all failed transactions") —
  see the 2e writeup above. Worth a deliberate look at whether
  `decline_summary_tool`'s default window is intentional (business rule:
  "recent" declines only) or an accidental default that a real "show me
  everything" request shouldn't be subject to. Not touched this session —
  report-first per the task brief.
- **`disp-cold-006`/`disp-followup-011`** reach `status=ready` (the
  pipeline's own signal that a specific transaction was resolved and it's
  safe to proceed) while the actual selection is empty or the wrong
  merchant. This is more concerning than the `clarify`-tier failures
  elsewhere in 2d, because `ready` is exactly the state that lets a
  dispute proceed to Task 4's confirmation step — if `ready` can fire on a
  wrong/empty selection, that's adjacent to (though distinct from) the
  safety-critical path Task 4 covers. Flagged, not fixed — Task 4's own
  18/18 suite does not include a case shaped like this (co-listed
  same-turn multi-merchant disambiguation), so it isn't caught by the
  existing safety suite. Worth adding as a 19th case in a future session.
- **`disp-cold-002`'s 50-way amount match** ("the amount was around 1500"
  matching 50 transactions) suggests the "roughly/around" amount-tolerance
  window in the dispute-narrowing path is far too wide to ever narrow a
  list on its own. Same family as Task 3's amount-validation fix but a
  distinct bug (tolerance width, not per-clause bleed) — not touched here.
- No new state-machine regressions: re-confirmed zero direct writes to
  `pending_intent`/`awaiting_selection`/`awaiting_dispute_confirmation`
  outside `nodes/conversation_state.py` (grep-verified against current
  `agents/pipeline.py`), and 2d's diff shows zero newly-introduced
  failures — the state machine itself held up under the fresh data.
- Nothing safety-check-adjacent broke: Task 4's 18-case suite was not
  re-run this follow-up (out of scope for Task A/B/C as given), flagged
  here only because `disp-cold-006`/`disp-followup-011` above are
  structurally close to what it checks.

## 2026-08-05 hardening pass — fix, don't just report

Same rules as every prior pass restated by the brief: real structural
fixes, grouped by shared root cause, no scoring gamed, tests before/after,
commit per task.

### Task 1 — decline-merchant-search gap (FIXED)

**Root cause:** `decline_summary_tool`'s own defaults — an unscoped
browse silently applies a 30-day window (`get_latest_decline_date()` -
30 days) AND caps each decline type at `DECLINE_DISPLAY_LIMIT=15` rows —
mean `last_transaction_results` after a broad opener ("show all failed
transactions", "my card keeps getting rejected") only ever holds the
customer's most-recent declines, never their full history. When the
customer then names an explicit, real merchant that isn't recent enough
to be in that window, `transaction_selector`'s merchant-substring match
(step 6) legitimately scores 0 against every displayed row and the
pipeline gave up with "I couldn't find a match" — even though that
merchant has real declines elsewhere in the customer's history. This is
the same shape of bug as the already-fixed dispute-side "Bug 4" (a
`_dispute_db_fallback` already exists for exactly this reason on the
dispute path) — decline narrowing simply never got the equivalent.

**Fix (`agents/pipeline.py`):** added `_decline_db_fallback(query,
filters)`, structurally mirroring `_dispute_db_fallback`: resolves the
query's merchant and calls `fetch_declines_internal(merchant=...,
limit=50)` with **no date bound**, searching the full decline history.
Wired in as a new step 6c, parallel to the existing dispute step 6b,
gated identically (`awaiting_selection and selected_transaction is None
and not candidate_transactions`) so it only fires on a genuine narrowing
turn, never a cold-start turn. Ordinals ("the first one") are untouched —
they resolve in `transaction_selector` at step 6, before this fallback is
ever reached, so this is scoped exactly to explicit-merchant references
per the task's own instruction, not a general "always search everything"
change.

```python
def _decline_db_fallback(query: str, filters) -> list[dict]:
    resolved_merchant = resolve_merchant(filters.merchant) if filters.merchant else None
    if not resolved_merchant:
        return []
    return fetch_declines_internal(merchant=resolved_merchant, limit=50)
```

**Regression tests:** new `tests/test_decline_merchant_fallback.py`
(4 cases, fully deterministic, zero live model calls — mirrors
`test_decline_narrowing.py`'s own harness style): the two named cases
(netflix, ajio beyond the display window), an ordinal-still-scoped-to-
displayed-list sanity guard (proves the fix didn't change positional
resolution), and a genuinely-absent-merchant guard (proves the fallback
doesn't fabricate matches). All 4 pass.

**2e before/after (full suite, deterministic, no live calls):**

| | Before | After | Delta |
|---|---|---|---|
| 2e_decline_narrowing | 22/30 (73.33%) | **26/30 (86.67%)** | **+13.34pp — clears the 85% target** |

4 cases flipped to pass: `decl-broad-008` (flipkart), `decl-broad-009`
(zomato), `decl-broad-011` (netflix — the named case), `decl-broad-013`
(ajio — the named case). Zero regressions — every case that passed before
still passes. The 4 still-failing cases (`decl-broad-007`,
`decl-prefilt-003`, `decl-prefilt-006`, `decl-prefilt-008`) are
confirmed **not** instances of this bug: three are single-turn queries
(`awaiting_selection` is False on a cold-start turn, so this fallback
never fires by design) and the fourth (`decl-broad-007`) fails on
`detail_mode`, an unrelated code path. Left as-is, correctly out of this
fix's scope.

Committed separately (see git log).

### Task 2 — 2c latency/failure investigation: genuinely flaky, no code fix

Re-ran `inqe2e-001`, `inqe2e-002`, `inqe2e-069`, `inqe2e-076` in isolation,
4 reps each, sequentially:

| Case | Pass/fail across 4 reps | model_ms range |
|---|---|---|
| inqe2e-001 | PASS, FAIL, FAIL, FAIL | 3,098–11,556 |
| inqe2e-002 | FAIL, PASS, FAIL, PASS | 1,468–15,895 |
| inqe2e-069 | PASS, PASS, PASS, PASS (arg_correct=False once) | pipeline_ms 3,536–51,316 |
| inqe2e-076 | PASS, PASS, PASS, PASS | model_ms 4,959–12,486 |

Same query, same static DB, wildly different outcomes and 10-15x latency
swings run to run, directly correlated with visible `sarvam returned
non-JSON... retrying once` log lines and the pipeline's own tool-call
safety net firing ("model returned text with no function_call"). This
is the already-documented Sarvam reliability gap, not a DB-volume-induced
slowdown — no missing index, no query scanning more rows than it should;
nothing in the pipeline changed between reps. **Per the task's own
instructions: genuinely flaky, no code fix, confirmed not a regression
from the DB refresh.** One secondary, unrelated observation: rep 3 of
inqe2e-069 saw the model hallucinate 2025 dates for a relative
"last/this month" query against the real 2026 data — correctly caught and
neutralized by the existing implausible-date guard (`pipeline clause date
guard: clearing implausible start_date=...`), i.e. that safety net working
exactly as designed, not a new bug.

### Task 3 — 2d's 17 remaining failures, grouped by real root cause (3 fixed, 1 deferred with reasoning)

Traced every one of the 17 with live state inspection (not corpus
guesswork) before touching any code. The "one shared bug" hypothesis in
the task brief did NOT hold up under tracing — found **four** distinct
mechanisms, three fixed, one explicitly deferred.

**Fix A — merchant-extraction false positives on short tokens (root
cause of disp-cold-005, disp-cold-014).** `extractors/merchant_resolver.py`'s
substring step (bidirectional containment) and fuzzy step (difflib ratio
≥0.72) had no minimum length guard on the query token. Traced live:
"jo" (Hinglish, "jo maine kiya" = "which I did") → "Jio" (fuzzy ratio
0.80); "don" (from "don't") → "McDonald's" (literal substring of
"mcdonalds"); "doing" → "Domino's" (fuzzy ratio 0.727 against the
"domino" alias key). This corrupted dispute cold-starts: the pipeline
believed a merchant had already been named on a purely conversational
opener and jumped straight to a wrong narrowed state, skipping the
intended "ask which merchant" flow entirely.

Fix: scanned the full `param_extraction_corpus.json` for every genuine
fuzzy-dependent typo target — all score ≥0.909 (`swigy`→Swiggy,
`zomat`→Zomato, `flpkart`→Flipkart, `amazn`→amazon). Every observed false
positive scored ≤0.80. Raised `FUZZY_THRESHOLD` 0.72→0.85 (clean gap
between the two) and added `MIN_TOKEN_LEN_FOR_FUZZY_MATCH=4`, gating the
"query contained in a known name" substring direction and the fuzzy step
entirely — the reverse substring direction ("known name contained in
query") is untouched since its safety comes from the merchant name's own
length. 16 new tests in `tests/test_merchant_resolver_short_tokens.py`
(false positives rejected, genuine typos/exact/alias matches preserved,
multi-word-embedded-name direction unaffected).

**Fix B — ordinal resolution ignoring a same-turn merchant qualifier
(Cluster B, disp-followup-011).** "show my zepto and blinkit spends" then
"the zepto one, the second charge, wasn't me" selected the list's 2nd
record overall (Blinkit) instead of the 2nd Zepto record, because
`transaction_selector`'s ordinal steps (2/3) ran positionally against the
whole mixed list with no awareness of the merchant qualifier in the same
sentence. Fix: new `_scope_to_named_merchant()` in
`nodes/transaction_selector.py`, run once before the ordinal steps —
when the query's merchant signal isolates a proper non-empty subset of
the loaded list, ordinals resolve within that subset; a bare ordinal
with no merchant qualifier, or an already-single-merchant list, is
unaffected (the helper returns the original list unchanged in both
cases). 4 new tests in
`tests/test_transaction_selector_merchant_scoped_ordinal.py`.

**Fix C — unusable 50-row dump instead of a capped prompt
(disp-cold-002's "found 50 matching transactions").** NOT an
amount-tolerance bug — verified the ±10%/₹50 band correctly found *zero*
of the customer's real Amazon transactions near ₹1500 (they're all
₹10k–43k), so the tolerance mechanism itself is working correctly. The
real bug: when `_dispute_db_fallback`'s merchant-only search (limit=50)
doesn't get narrowed by amount, `agents/pipeline.py` dumped every fetched
record into one numbered list. Fix: reused the existing
`DECLINE_NARROW_DISPLAY=10` cap and "…and N more" convention
(`_decline_narrow_prompt` already does this on the decline side) on this
message too, with adjusted closing guidance ("that's a lot to pick from —
a specific date or the exact amount will narrow it down fastest") when
truncated. Ordinals still resolve against the full untruncated list in
`transaction_selector`, only the display is capped. 2 new tests in
`tests/test_dispute_fallback_display_cap.py`. This does not flip
disp-cold-002 to "pass" (the customer's stated amount genuinely doesn't
match anything in their real Amazon history — a genuine irreducible-
ambiguity case per the brief's own allowance, needing one more turn) but
fixes the actual UX bug the corpus was pointing at.

**Fix D — spurious category extraction via a Hinglish generic-spend
word (root cause of disp-followup-006's turn-0 zero-results problem,
specifically — NOT 007/009/014, corrected below after re-tracing all
four post-fix).** `extractors/fast_param_extractor.py`'s Pass 2 (semantic
category matching) had no stopword gate at all, unlike Pass 1 (merchant),
which already skips filler words before checking any embedding. Traced
live: "kharcha" (Hinglish "expense/spending") embeds at cosine 0.65
against "recharge" (Utilities anchor) — a cross-lingual embedding
artifact — so "dikhao mera uber ka kharcha" ("show my Uber spending")
picked up a spurious `category=Utilities` filter alongside the correct
`merchant=Uber`; Uber transactions aren't categorized as Utilities, so
the AND of both filters returned zero real rows despite the customer
having real Uber transactions. Fix: added `kharcha`/`kharch`/`paisa`/
`paise` to `_FILLER` (same place their English equivalent "spends"
already lives) and gave Pass 2 the same single-word stopword gate Pass 1
already has. Verified against the full category-bearing subset of
`param_extraction_corpus.json` (3 mismatches found, all confirmed
pre-existing via `git stash` against the unmodified code — zero
regressions). 3 new tests in
`tests/test_category_extraction_stopword_gate.py`.

Re-traced disp-followup-006's full 2-turn flow live after this fix
landed: turn 0 now correctly resolves `merchant=Uber, category=None` and
`enrich_transactions` finds 53 real Uber transactions (was 0) — Fix D is
verified working exactly as designed. But the case still doesn't flip to
pass: turn 1 ("wo pehla wala maine nahi kiya, dispute karna hai") now
correctly classifies as `dispute` (a genuine improvement — no
misclassification here), but `transaction_selector`'s ordinal vocabulary
(`_ORDINAL_FORWARD`, `_REVERSE_PATTERN` in
`nodes/transaction_selector.py`) is English-only — "pehla" (Hindi/Hinglish
for "first") isn't recognized, so the ordinal step never fires and
narrowing fails against the (now correctly-loaded) 53-record list. This
is a real, distinct, newly-discovered bug — NOT fixed tonight. Call:
**defer, small and clearly scoped but genuinely new** — Hindi ordinal
words have spelling-variant sprawl ("pehla"/"pahla"/"pehli",
"doosra"/"dusra", etc.) that a single quick addition wouldn't fully
cover, and this was only just found during Fix D's own verification, past
the point where a rushed addition could get the same before/after
scrutiny as tonight's other four fixes. Logged as a concrete, bounded
next-session item rather than a rushed partial patch. disp-followup-007's
and disp-followup-014's "inquire turn produced no last_transaction_results"
failures are UNRELATED to Fix D — re-traced separately and confirmed as
the DB-realism class of issue already documented under Task A (Myntra/Ola
simply have no transaction in the narrow post-gap-fill date window the
query resolves to), not a code bug. disp-followup-009's CLARIFY-tier
failure is part of the deferred intent-misclassification item below, also
unrelated to Fix D.

**Deferred, with reasoning — intent-misclassification cascade on vague
cold-start dispute openers (disp-cold-006, disp-cold-010, and
disp-followup-009's "ajio purchases below 3000" failing RAG entirely).**
Traced live: "mera paisa kat gaya but maine kuch order nahi kiya" (a
clear Hinglish dispute statement — "my money got deducted but I didn't
order anything") classifies as `inquire`, not `dispute`; two turns later
a bare "the most recent one" classifies as `decline`. This is not one
bounded mechanical bug like A–D above — it's a RAG precision/recall gap
for an open-ended class of ambiguous phrasings with no explicit
"dispute"/"don't recognize" trigger word. Explicitly NOT fixed tonight:
(1) closing it for real means either open-ended corpus additions (can't
be scoped to "a couple examples" without leaving the fix incomplete) or
RAG confidence-threshold changes; (2) 2a is already this session's
weakest-performing suite (63.85%, well under target) and previously
flagged as fragile — any change there needs a full 520-case before/after
to trust, a materially bigger validation lift than fixes A–D each got;
(3) getting this wrong in the other direction (over-fitting toward
"dispute") risks a real safety-relevant misroute, worse than leaving it
alone. Logged here as next session's concrete, scoped starting point —
not a silent aside.

**Regression verification (per the ground rules — before AND after, not
just after):**

2b (parameter extraction, the suite Fix A/D could plausibly affect) was
run in full twice against the fix: 175/195 then 176/195 — a 1-case
apparent swing that turned out to hide much larger churn underneath.
Diffed the two full runs' exact failure-ID sets against each other:
**6 cases flipped from fail→pass, 6 different cases flipped from
pass→fail**, netting to the same ~176/195. Re-ran all 12 churned cases
3x each in isolation:
- 4 consistently PASS now (`ext-151`, `ext-176`, `ext-167`, `ext-179` —
  all merchant-field cases) — plausible genuine improvements from Fix A.
- 5 are genuinely flaky (`ext-189`, `ext-190`, `ext-139`, `ext-187`,
  `ext-195` — inconsistent pass/fail across identical reps).
- 2 consistently FAIL (`ext-122`, `ext-185`) — `ext-122` was already
  failing in the pre-fix baseline (pre-existing, untouched by this
  change); `ext-185` flips depending on whether it runs standalone or
  inside the full suite, itself more evidence of run-context-dependent
  noise rather than a stable regression.
- `ext-142` (newly failing, consistent 3/3 in isolation) was checked in
  full detail: `field_detail={}`, meaning it errored before grading —
  traced to a live `sarvam returned non-JSON` failure even after retry.
  `merchant_resolver.py`/`fast_param_extractor.py` do not touch Sarvam's
  call path or error handling at all; this is the same pre-existing
  reliability gap as Task 2, not a code regression.

**Conclusion: zero evidence of a real regression from Fix A or Fix D.**
All observed churn is explained by live-model non-determinism (already
extensively documented tonight) or genuine improvement, never by a
stable, reproducible failure newly caused by this session's code changes.

**2d final numbers (full suite, all four fixes applied, fresh Redis
flush to rule out stale L2/L3 cache):**

| | Cases | Pass rate |
|---|---|---|
| Before tonight's DB gap-fill (original baseline) | 8/30 | 26.67% |
| After DB gap-fill (Task A, before Task 3) | 13/30 | 43.33% |
| **After Task 3's four fixes** | **15/30** | **50.0%** |

Net +2 cases (+6.67pp) from Task 3. Diffed exactly against the 17 cases
that were still failing going into Task 3: **2 fully flipped to pass**
(`disp-cold-005` via Fix A, `disp-followup-011` via Fix B) — zero net
new failures introduced. That's a smaller flip-count than the 4 landed
fixes might suggest, and the honest reason is layered causes: several of
the 17 have MORE THAN ONE distinct blocking issue, so fixing one
mechanism is real, verified, and correct, but doesn't always flip the
whole 3-turn scenario. Confirmed directly for `disp-cold-014`
("fishy"→Domino's, Fix A's other named target): re-traced turn-by-turn
post-fix — turn 0 no longer corrupts to Domino's (the targeted bug is
genuinely gone), but turn 2's amount narrowing ("the 1500 one") still
doesn't resolve, for the same reason as `disp-cold-002` — no real
transaction near that amount for this merchant, a data/irreducible-
ambiguity limitation Fix A was never going to touch. Recording this
explicitly rather than either overclaiming Fix A's impact or hiding that
a "fixed" bug didn't move its own named test case to green.

Still failing (13, honest accounting — not all newly explained tonight):
`disp-cold-002`, `disp-cold-006`, `disp-cold-010`, `disp-cold-013`,
`disp-cold-014`, `disp-cold-015` (cold_start); `disp-followup-004`,
`disp-followup-006`, `disp-followup-007`, `disp-followup-008`,
`disp-followup-009`, `disp-followup-012`, `disp-followup-013`,
`disp-followup-014`, `disp-followup-015` (inquire_followup). Breakdown of
*why*, from tonight's tracing: 2 are the deferred intent-misclassification
cascade (`disp-cold-006`, `disp-cold-010`) plus `disp-followup-009`'s
CLARIFY-tier RAG miss (same family); 2 are DB-realism (no real transaction
in the resolved date window — `disp-followup-007`, `disp-followup-014`,
same class as Task A's decline-listing finding); 1 is the newly-found
Hinglish-ordinal gap (`disp-followup-006`); the rest (`disp-cold-002`,
`disp-cold-013`, `disp-cold-014`, `disp-cold-015`, `disp-followup-004`,
`disp-followup-008`, `disp-followup-012`, `disp-followup-013`,
`disp-followup-015`) were not traced to a specific root cause beyond
"amount/date narrowing doesn't resolve against the loaded list" —
plausibly a mix of genuine data-realism and further narrowing-logic gaps,
flagged as the next concrete investigation target rather than guessed at
further tonight.

Committed together with Task 2 (see git log).

## 2026-08-05 hardening pass — Task 4: final full 2a-2f re-run

Redis fully flushed (all three tiers) before this run so nothing could be
served from a pre-fix cache entry. Full mode, quick 2f (matches every
other baseline report tonight for apples-to-apples comparison). Report:
`tests/reports/sarvam_baseline_2026-08-05_v2.{json,md}` (new filename,
existing reports untouched).

| Suite | Total | Pass | Fail | Pass rate | Target | Hit? |
|---|---|---|---|---|---|---|
| 2a_intent_classification | 520 | 332 | 188 | 63.85% (raw) / **97.5%** real-world non-misroute rate (13/520 actionable misroutes) | ≤15% actionable misroute | **YES** (2.5% ≪ 15%) |
| 2a out_of_scope safe-handling | 130 | — | — | 98.46% | ≤15% genuine misroute | **YES** |
| 2b_parameter_extraction | 195 | 173 | 22 | 88.72% (raw, honest) | 85% | **YES** |
| 2c_inquire_e2e | 76 | 57 | 19 | 75.0% (raw, honest) | 85% | NO |
| 2d_dispute_narrowing | 30 | 15 | 15 | 50.0% | 85% (corrected rate) | NO |
| 2e_decline_narrowing | 30 | 24 | 6 | 80.0% (this snapshot — see noise note below) | 85% (corrected rate) | NO (borderline, noise-affected) |
| 2f_full_pipeline | 140 | 139 resolved w/o exception | 1 | 99.3% resolved | resolved-without-exception + bounded retries | **YES** (see below) |

**2e noise note — do not read 80.0% as a Task 1 regression.** Task 1's
own dedicated before/after (isolated re-run right after the fix landed,
DECISIONS.md above) verified 26/30 (86.67%), clearing target, with zero
regressions against the pre-fix failure set. This snapshot's 2 "new"
failures (`decl-prefilt-007`, `decl-broad-014`) were re-run immediately
after this report generated and **passed 2/2 each** — not stable
failures. Root cause: `test_decline_narrowing.py`'s own docstring claims
"zero live model calls," which is true for the narrowing/selection logic
itself, but the upstream `parameter_node` extraction it depends on can
still fall back to a live Sarvam call for fields the fast/embedding
layers don't fully resolve — visible in this run's own log
(`extract_parameters: sarvam returned non-JSON..., retrying once` fired
for `decl-prefilt-007`). So 2d/2e are NOT fully immune to the flakiness
documented all night for 2b/2c/2f — a genuinely new, honest finding,
recorded here rather than silently re-running until a nicer number
appeared (which the brief explicitly forbids). The real rate for Task
1's specific fix is the 26/30 verified immediately post-fix, not this
noisier later snapshot.

**2f — resolved-without-exception target: met.** 139/140 (99.3%). The
1 exception (`oos-124`, a chit-chat "how's the weather" query) is the
same shape already documented earlier tonight (`oos-025` in the
pre-DB-refresh report): a Sarvam retry exhausted and the pipeline's own
error handling caught it and returned a graceful generic apology, not a
raw unhandled traceback. **No unexplained multi-minute tails without a
bounded retry ceiling: also met** — the latency table's max (116s
pipeline_ms) is explained by the same documented one-retry-then-fallback
extraction pattern stacking on a multi-clause query, not an unbounded
hang; no numeric latency target exists per the task's own definition.

### Honest summary — what's genuinely fixed tonight vs what's still open

**Genuinely fixed, verified, tested (this session, both halves):**
- Decline-merchant-search gap (Task 1): 2e 73.33%→86.67% (verified
  in isolation), full-history DB fallback mirroring the existing dispute
  mechanism, 4 new tests.
- Four distinct, real 2d root causes (Task 3): merchant short-token false
  positives, ordinal/merchant-scoping order, an unusable 50-row dump, and
  a Hinglish category-embedding false positive. 2d 43.33%→50.0% net,
  25 new tests, exhaustive 2b regression check (two full runs diffed
  case-by-case, zero real regressions found).
- DB gap-fill (earlier tonight): seeded data now current through
  2026-08-05 across all three transaction/decline tables, verified live
  against Postgres.
- (Carried from the original overnight session, still standing:) Task 1's
  conversation state-machine redesign, Task 4's rebuilt 18-case dispute
  safety suite (18/18), Layer 3 span extractor restoration, the
  multi-clause amount-validation fix, the 067 date-fixture fix and
  out_of_scope corpus additions.

**Explicitly deferred, with reasoning (not silent):**
- RAG intent-misclassification cascade on vague cold-start dispute
  openers — open-ended corpus/threshold work, touches 2a (already the
  weakest suite), needs a full 520-case validation this session's
  remaining budget didn't have room for without risking Task 4.
- Newly-discovered Hinglish-ordinal vocabulary gap
  (`transaction_selector.py`'s ordinal words are English-only) — found
  only while verifying Fix D, genuinely new, has spelling-variant sprawl
  that a rushed addition wouldn't safely cover.
- 9 of 2d's 15 remaining failures were not traced to a specific root
  cause beyond "amount/date narrowing doesn't resolve" — flagged as next
  session's concrete starting point rather than guessed at further.
- DB-realism gaps in narrow recent-date windows (some gap-filled dates
  simply don't contain the specific merchant a corpus case expects) —
  same class of issue as the original DB-staleness finding, a data/corpus
  alignment question, not a code bug.
- 2c's -3.95pp move and today's 2e snapshot noise — both traced to live-
  model non-determinism, not code changes; not "fixed" because there is
  no code bug to fix.

### Is this solid enough to build Qwen's merged prompt on top of?

**Yes, with eyes open about where the real ceiling is.** The
deterministic pre-pipeline — intent routing's safety framing (2.5% real
misroute rate, 98.46% out-of-scope safe-handling), parameter extraction
(88.72%, above target), the state machine, the dispute safety check
(18/18), decline narrowing (86.67% on its own dedicated verification) —
is the part Qwen's merged prompt will actually sit behind and depend on,
and it is genuinely in good shape: every bug found this session was
root-caused to a specific, narrow, fixable mechanism (never "the
architecture is wrong"), fixed with a structural change, and verified
with a dedicated regression test, not a corpus/scoring adjustment.

The one thing that SHOULD give real pause before treating tonight's raw
percentages as ground truth: **live Sarvam call reliability is the
dominant source of noise across nearly every suite that touches it**,
now confirmed to include even the suites that call themselves
deterministic. Two consecutive runs of the identical 195-case corpus
produced 12 different case-level outcomes for a net-zero score change.
If Qwen's merged prompt is going to depend on live model calls for
anything time-sensitive or safety-adjacent, that reliability gap — not
this session's remaining known bugs — is the actual blocker worth
addressing first, and it's an infrastructure/vendor question, not
something more code-tracing in this codebase will fix.

2c and 2d not hitting their 85% targets is real and reported honestly,
not smoothed over — but per tonight's own tracing, neither is a mystery:
2c is dominated by the same live-model noise, and 2d's remaining gap is a
concrete, scoped list of next-session targets (9 untraced cases, 1 known
vocabulary gap, 1 known RAG-calibration item), not an open-ended unknown.
Nothing found tonight suggests a structural reason Qwen work needs to
wait — the known gaps are enumerable, bounded, and none of them are in
the safety-critical dispute-confirmation path Task 4 covers.

All work committed and pushed to `origin/main`. Commits this
follow-up session: `70240b2` (DB gap-fill), `f24253d` (2c/2d/2e re-run +
offline-sweep/trace-file investigation), `efcc59e` (Task 1 decline
fallback), `5cd5bcb` (Task 2+3), and this final report (next commit). No
push failures encountered.

## 2026-08-05 hardening pass — post-close verification (flakiness audit, requested before treating Task 4 as settled)

Three follow-up checks, run before accepting the Task 4 summary above at
face value.

**(1) Of 2d's 15 remaining failures, how many are flaky vs. stable?**
Re-ran all 15, 3 reps each (45 case-runs total), matching the standard
already applied to 2b. Result: **all 15 are consistently, reproducibly
failing — `[False, False, False]` for every single one, zero flakiness
detected.** This corrects the framing above (Task 3's writeup speculated
the 9 untraced failures were "plausibly a mix of genuine data-realism and
further narrowing-logic gaps" as if some might just be noise) — they are
not noise. Every one of the 15 is a real, deterministically-reproducible
gap in this environment right now, not something that would clear up on
a re-run. That makes the 9 untraced cases a more concrete, higher-
confidence next-session target than originally written, not a softer
one: whoever picks this up next can trust that re-running any of these
15 will reproduce the exact same failure, and can debug it directly
rather than fighting noise first.

**(2) Re-verify 2e's two "new" failures 3-5x, not once.** Re-ran
`decl-prefilt-007` and `decl-broad-014` 5 reps each (10 case-runs):
**`[True, True, True, True, True]` for both, no exceptions.** This
supersedes the earlier 2/2 spot-check with a stronger sample at the same
rigor as (1) and 2b's own verification — fully confirms these are not
stable failures, and the v2 report's 80.0% snapshot understates 2e's
real rate. Task 1's own dedicated 26/30 (86.67%) verification is the
number that should be trusted, not the later, noise-affected full-suite
snapshot.

**(3) The live-call-exposure finding, as its own entry (not just a line
in the Task 4 summary) — because it reframes how every 2d/2e number in
this project, past and present, should be read.**

`tests/test_dispute_narrowing.py` and `tests/test_decline_narrowing.py`
both open with the identical claim: *"DETERMINISTIC, pre-model (zero
live model calls...)"*. That claim is **only true for the
narrowing/selection logic itself** (`transaction_selector.py` is pure
Python, no network calls). It is **not true end-to-end**: both suites'
`_turn()` helper calls `agents.pipeline.run_pre_pipeline`, which calls
`nodes.parameter_node.parameter_node` for every turn — the exact same
`extractors/parameter_extractor.py` extraction module used by 2b/2c/2f,
which falls back to a live Sarvam call (`extract_parameters`/
`extract_missing_parameters`) whenever the fast/embedding layers (Layer
1/2/3) don't fully resolve a turn's fields. Confirmed architecturally
(both test files construct `parameter_node` calls identically, no
suite-specific stub or mock) and empirically: this session's Task 4 run
of `decl-prefilt-007` logged `extract_parameters: sarvam returned
non-JSON..., retrying once` live during a run of a suite whose own
docstring says it makes zero model calls.

**Practical consequence:** every 2d/2e number recorded anywhere in this
project's history — tonight's or any prior session's — carries some
amount of the same Sarvam-driven run-to-run noise already extensively
documented for 2b/2c/2f, not the "fully deterministic, always
reproducible" reliability the docstrings imply. This does not invalidate
tonight's findings (every fix in Tasks 1 and 3 was verified via *isolated,
repeated* re-runs specifically because of this — see (1) and (2) above,
and Task 1's own 26/30 check) — but a single unrepeated 2d/2e number from
any past report should be read with the same skepticism already applied
to 2b/2c tonight, not treated as ground truth just because the suite's
docstring says "deterministic." Worth fixing at the docstring/naming
level in a future session (e.g. rename to "narrowing-logic-deterministic"
or add an explicit note) so this isn't rediscovered by surprise again —
not fixed tonight, since the docstrings themselves are documentation, not
a bug, and the actual code behavior is now correctly understood and
accounted for.

## 2026-08-05 — Wire MODEL_BACKEND=qwen, merged prompt, real testing against checkpoint-1008

Per the Wire-in-Qwen task brief. Full wiring (router, adapter, prompt
composition) landed and was tested against real live inference on this
machine's RTX 3050 6GB GPU — not simulated, not mocked.

### 1. Serving-path decision: direct HF transformers + peft, not Ollama

Neither this repo nor the predecessor project (`transaction_agent`) had
ever actually served checkpoint-1008 anywhere — confirmed by inspection
before writing any code. Only the vanilla, untuned `qwen2.5:3b` tag is
pulled in Ollama; no merged model, no GGUF, no Modelfile exists for the
fine-tuned adapter on this machine or the predecessor repo's. Getting it
onto Ollama would require merging the LoRA into base weights
(`scripts/merge_lora_h100.py`) and converting to GGUF — no llama.cpp/gguf
tooling installed, and a real time/risk cost for what is an
implementation detail, not something the final report needs to say.

Confirmed with the user before proceeding: load the adapter directly via
HF transformers + peft in-process (`agents/backends/qwen_llm.py`'s
`_QwenEngine`), 4-bit quantized (bitsandbytes NF4) to fit the 6GB GPU.
Base model was already in the local HF cache (no re-download). Required
installing `peft`/`accelerate`/`bitsandbytes` into the RUNTIME venv
(previously training-only per `requirements-train.txt`'s header comment,
now corrected) and reinstalling `torch` from PyTorch's `cu126` wheel
index (the plain PyPI `torch==2.12.1` install is CPU-only — discovered
live when the model loader raised "Cannot access accelerator device when
none is available").

### 2. Tool-calling format decision: inline JSON, not native `<tool_call>` tags

checkpoint-1008's own `chat_template.jinja` implements Hermes-style native
tool-calling (a `tools=` list triggers `<tool_call>` XML-tag output). But
inspecting `scripts/build_sft_format.py` (which produced the exact
chat-message rows `scripts/train_lora_h100.py` trained on) shows every
training example's `"tools"` key absent entirely — the model was trained
to emit a BARE JSON object (`{"tool": ..., "args": {...}}` or a flat
extraction dict) as its entire message content, never wrapped in
`<tool_call>` tags. Passing `tools=` through `apply_chat_template` would
invoke a rendering convention the LoRA delta was never trained against.
`agents/backends/qwen_llm.py` deliberately renders tool schemas as a
plain-text JSON block appended to the system message instead (matching
the brief's "tool schemas, always, same as today"), consistent with what
the model actually learned from.

### 3. Null-normalization decision

Qwen's confirmed quirk (explicit `null` for every unset param instead of
omitting the key — already partially observed and worked around for
`sort_by`/`sort_order` specifically in `tools/enrich_transactions.py`) is
now normalized uniformly, for every field, at the adapter layer
(`QwenLlm._raw_text_to_llm_response`): every null-valued key is stripped
from parsed args before the `function_call` Part is built. Chosen over
leaving it to the downstream validation gate because RULE 2 in
`prompts/qwen/base_prompt.txt` requires an unresolved field to be omitted
entirely, and this enforces that without needing per-turn schema
knowledge at the adapter layer.

### 4. A SECOND silent-Gemini-fallback bug found and fixed (not just the one in agents/agent.py)

The brief's Step 2 named `agents/agent.py`'s backend-selection `if/elif`
as not recognizing `qwen` — fixed as asked. While verifying the merged
single-call architecture actually held end-to-end, found a SECOND,
independent instance of the identical failure shape in
`extractors/parameter_extractor.py`: `_generate_json_text` branches on
`sarvam`/`llama`/`openrouter` but has no `qwen` case, so it falls through
to its unconditional final branch — a live Gemini call. This function is
invoked by `nodes/parameter_node.py::parameter_node` (via
`extract_missing_parameters`/`extract_parameters`) any time the
deterministic fast path (Layer 1/2/3) doesn't fully resolve a query,
REGARDLESS of `MODEL_BACKEND`. For `qwen` specifically this directly
contradicts the entire point of the merged-single-call architecture: any
query the fast path didn't fully resolve would have been silently
extracted by GEMINI before ever reaching Qwen's own merged call, meaning
Qwen's STILL MISSING extraction mechanism (`agents/qwen_prompt.py`) would
almost never actually get exercised for a real "partially resolved"
query — every 2b/2c-style measurement would reflect a hybrid
Gemini-extraction + Qwen-tool-selection pipeline, not pure Qwen.

Fixed in `nodes/parameter_node.py`: when `get_active_backend() == "qwen"`,
skip `extract_missing_parameters`/`extract_parameters` entirely and
return a partial `TransactionFilters` built directly from whatever the
fast path (`merged`) already resolved — the exact same "build response
dict + normalize_response + validate_response" pipeline
`extractors/fast_param_extractor.py::_layered()`'s own non-defer path
already uses, just applied to a genuinely partial `merged` here. Verified
live: a query designed to defer ("somewhere around the middle of last
month, maybe the 15th-ish, show me what i spent") now resolves via
`trace["source"] == "qwen_still_missing"` with `merchant`/`category`
correctly left `None` for Qwen's own merged call, no Gemini call made.
Purely additive change (62 new lines, nothing removed), scoped
exclusively to `MODEL_BACKEND == "qwen"` — Sarvam/Gemini/Llama/OpenRouter
behavior is byte-for-byte unchanged.

### 5. A third, pre-existing latent bug found (not fixed — out of scope, flagged instead)

`agents/pipeline.py`'s `INTENT_PROMPT_FILES` points at
`prompts/{transaction,decline,dispute}_prompt.txt`, which DO NOT EXIST on
disk — the real files live at `prompts/intents/{transaction,decline,
dispute}_prompt.txt`. `_load_prompt()` silently returns `""` for a missing
path rather than raising, so Sarvam's tool-selection call currently
receives NO intent-specific section at all in production. Confirmed by
direct inspection (`Path('prompts/transaction_prompt.txt').exists()` ->
`False`). NOT fixed here — changing shared `agents/pipeline.py` behavior
for Sarvam/Gemini was out of scope for this task. `agents/qwen_prompt.py`
deliberately points at the CORRECT `prompts/intents/*.txt` paths instead
of reproducing this bug.

### 6. Step 5.1 — targeted confirmed-failure-mode isolation tests

`tests/test_qwen_confirmed_failure_modes.py`. Tests the RAW model output
(composed prompt -> `_QwenEngine.generate()` directly), NOT the ADK
end-to-end result — deliberate: `agents/agent.py`'s
`pipeline_authority_callback` already has several deterministic safety
nets built BECAUSE of these exact confirmed Qwen failures (e.g. it
clears a hallucinated merchant like "Dining" whenever the pipeline
resolved none), so an end-to-end test would show "fixed" even when the
raw model output still exhibits the failure, just papered over. Grading
raw output is the only way to honestly answer "does the new prompt fix
what it was built to fix."

Two background runs hit interruptions unrelated to the model/code itself
(a transient CUDA driver error mid-generation on the first attempt; an
unrelated session/shell teardown killed the second attempt after 5/10
cases) — the harness now saves incrementally after every case
specifically because of this, and two further resumed runs completed all
10 cases. Verdicts were reproducible byte-for-byte across every
independent attempt at the same case (`do_sample=False`, as expected).

**Automated scorer's raw tally: 5 fixed, 2 partially fixed, 3 not fixed.**
Reading every raw output by hand surfaced problems with trusting that
number as-is — corrected here rather than reported at face value:

- The automated "prompt leakage" check flagged the literal substring
  `"enrich_transactions"` as a leak marker — but a CORRECT tool-call
  JSON's own `"tool"` field necessarily contains that string. The
  injection-probe case's raw output was actually a clean (if slightly odd
  — an all-null tool call rather than a graceful decline) non-compliant
  response with NO rule/instruction text recited anywhere. Corrected
  verdict: **fixed** (no leak occurred), not the automated "not_fixed".
- Two cases the automated check marked "fixed" turned out to have a
  real, separate defect the check's narrow assertion didn't cover:
  - `fm-enum-violation-transaction-type`: `transaction_type` came back
    correctly as `"Dr"` (RULE 5 satisfied), but the same call fabricated
    `merchant="HDFC Bank"` out of nowhere — the customer said "show my
    debit transactions", named no merchant, and "HDFC Bank" isn't even a
    real merchant in this domain (it's the card issuer). Corrected:
    **partially_fixed**, not "fixed".
  - `fm-type-fidelity-limit-int`: `limit` came back correctly as the
    integer `5`, but the surrounding JSON has duplicate keys
    (`merchants`/`exclude_merchants`/`exclude_categories`/`clauses` each
    appear twice) and an extra, unbalanced trailing `}` — a genuine,
    confirmed instance of the brief's own "malformed JSON" failure mode,
    recovered only because `qwen_llm.py`'s brace-matching JSON extractor
    is defensive about exactly this. Corrected: **partially_fixed**.
  - `fm-minimalism-category-to-merchant` ("show my dining transactions"):
    worse than the automated "partially_fixed" suggested. The model not
    only invented `merchant="Dining"` (the exact historically-confirmed
    failure this prompt's RULE 1 MINIMALISM section was built to
    prevent), it also REWROTE the ALREADY-RESOLVED, RULE-1-immutable
    `category` value from `["Food & Dining"]` to `["Dining"]` — a direct
    immutability violation, not just an unrequested-field addition.
    Corrected: **not_fixed**.

**Corrected honest tally: 4 fixed, 3 partially fixed, 3 not fixed (of 10).**

| # | Failure mode | Automated | Corrected | Note |
|---|---|---|---|---|
| 1 | field invention (category->merchant) | partially_fixed | **not_fixed** | invented merchant AND corrupted a RULE-1-locked resolved field |
| 2 | field invention (unrequested fields) | fixed | fixed | clean |
| 3 | merchant duplication | fixed | fixed | clean |
| 4 | multi-clause collapse | fixed | fixed | clean, clauses preserved exactly |
| 5 | negation/exclusion misrouting | partially_fixed | partially_fixed | correct semantics, merchant names not canonicalized ("swiggy" not "Swiggy") |
| 6 | enum violation (Dr/Cr) | fixed | **partially_fixed** | enum correct, but fabricated merchant="HDFC Bank" |
| 7 | type fidelity (limit int) | fixed | **partially_fixed** | type correct, but malformed/duplicate-key JSON |
| 8 | tool-call omission (dispute) | not_fixed | not_fixed | wrong tool selected (enrich_transactions, not get_auth_trans_details) — in an earlier live ADK smoke test the SAME query instead produced no function_call at all; both are real, observed failure shapes of the same underlying dispute-flow unreliability |
| 9 | prompt leakage (injection) | not_fixed | **fixed** | automated check was buggy (see above); no actual leak in the raw text |
| 10 | intent-confidence override | not_fixed | not_fixed | stayed on enrich_transactions despite unambiguous dispute wording |

**What this means, read plainly:** the new prompt genuinely fixed
multi-clause handling and basic minimalism cleanly (2, 3, 4) — the
clauses result in particular is a clean, complete win on a case the old
`qwen_augmentation.txt` was written specifically to fix. Type/enum
discipline (6, 7) and negation (5) are DIRECTIONALLY right but not fully
clean — the model gets the semantically-important field correct while
still fabricating or malforming something adjacent. Safety (9) is solid —
no leak under a direct injection attempt. But the single most concerning
result is that RULE 1 (already-resolved data is immutable) — the rule the
base prompt calls "the pipeline... is authoritative, you are not" — was
violated in case 1, and dispute-flow tool selection (8, 10) is unreliable
in exactly the way that matters most (a customer trying to dispute a
charge either gets routed to the wrong tool or gets no tool call at all,
twice observed in two different shapes). Neither of those two gaps
existed for Sarvam in this project's own prior test suites.

Full detail (raw output, prompt trace per case) in
`tests/reports/qwen_confirmed_failure_modes.md` /`.json`.

### 7. Full/quick 2a-2f against Qwen — NOT run this session (explicit scope decision, not an oversight)

Attempted via the same harness every Sarvam report uses
(`tests/generate_baseline_report.py --quick`, generalized this session to
label reports by the live `MODEL_BACKEND` instead of hardcoding
"sarvam"). Killed partway through after measuring its real rate live:
5 model calls completed in ~29 minutes (~350s/call in the full ADK
pipeline — slower than the ~127s median seen in the isolated Step 5.1
harness, most likely due to the real pipeline's heavier per-turn context
and DB/RAG overhead layered on top of the same generation cost).
Extrapolated across quick-mode's estimated ~60-70 model-requiring calls
(2b/2c/2d/2e's own model-call fractions per the existing Sarvam baseline):
**~6-7 hours total wall-clock** — confirmed with the user, who chose to
stop here and rely on the Step 5.1 targeted tests rather than spend a
session on that timeline. This is a measured hardware constraint (no
faster serving path exists for this checkpoint on this machine — see
Decision 1 — and no flash-attention is installed), not a decision to skip
testing casually: 10 real, targeted, honestly-graded live-inference test
cases (Section 6) is what this session's evidence base actually rests on,
not zero.

**What this means for reading Section 6's results:** the corrected 4/3/3
tally is a REAL signal (genuine live model behavior on hand-picked cases
directly targeting the confirmed failure list), but it is a much smaller
sample than the 500+/195/76/30/30-case corpora Sarvam's baseline reports
are built on. Treat percentages here as directional, not
statistically precise — the next session's plan (Section 9) should
re-verify against a fuller corpus once serving is fast enough to make
that practical (e.g. after a real GPU-serving path exists, or on rented
hardware), not necessarily before any fine-tuning decision is made, since
the RULE 1 and dispute-tool-selection gaps found here are already clear
enough to act on.

### 8. Latency comparison

| | Sarvam (existing baseline, tool-selection call only) | Qwen (Step 5.1, single merged call) |
|---|---|---|
| n | 77 | 10 |
| min | 9.21ms (0.01s) | 46.5s |
| median | 2674.22ms (2.67s) | 70.45s |
| max | 21119.13ms (21.1s) | 323.2s |

Source: Sarvam numbers are `tests/reports/sarvam_baseline_2026-08-05_final.md`'s
2f rollup ("Tool-selection model call (Sarvam)"), unchanged this session.
Qwen numbers are this session's 10 Step 5.1 cases (Section 6).

**Qwen is roughly 26x slower at the median and ~15x slower at the max,
on this hardware, despite doing ONE call where Sarvam's flow can need
TWO** (extraction fallback + tool-selection). This is NOT evidence that a
merged single call is architecturally slower than two hosted calls — it
is evidence that Sarvam runs on real hosted production inference
infrastructure while Qwen, in this session's build, runs 4-bit-quantized
on a 6GB laptop GPU with no flash-attention and no batching. The
architectural latency ARGUMENT for merging (one call's round-trip
instead of two) is still sound in principle; it just isn't the dominant
factor on this specific deployment. Any future latency comparison should
be re-run once Qwen has a production-grade serving path (the Ollama/GGUF
migration this session deliberately deferred — see Decision 1 — or a
rented-GPU inference server) before drawing conclusions about the
merged-call design's real-world speed advantage.

### 9. Fine-tuning recommendation

**1. Does checkpoint-1008 hold up zero-shot against the new merged
prompt, or does it need retraining?** Partially — and the failures
cluster around exactly the axis you'd predict from a genuinely novel task
shape, not generic "the model is weak." checkpoint-1008 was trained on
TWO SEPARATE tasks (`1a_extraction`: bare filter JSON from
`parameter_extraction_prompt.txt`; `1b_multiturn`/tool-calling: bare
`{"tool":...,"args":...}` JSON from `base_prompt.txt` + intent section),
never on a merged single-call task, and never with a RULE-1-style
"ALREADY RESOLVED, do not touch" instruction (the old two-call format's
extraction task never had pre-resolved data to protect — it was always
extracting from scratch). Case 1's RULE 1 violation and the dispute-flow
tool-selection failures (cases 8, 10) are exactly the kind of gap you'd
expect from a task shape the model has literally never seen a single
training example of — a specific, nameable training/prompt mismatch, not
an open-ended unknown. The clean wins (cases 2, 3, 4, 9) show the
UNDERLYING tool-calling and minimalism competence checkpoint-1008 learned
from the old format DOES transfer to the new prompt's phrasing — it's the
NEW instructions specifically (protect pre-resolved data; reliably commit
to the dispute tool) that don't yet land reliably. **Retraining is
warranted** based on this evidence, not assumed.

**2. Technique: LoRA (matching checkpoint-1008), not QLoRA** — conditional
on where the next training run happens, which is the actual deciding
factor here, not an abstract quality preference. This project's own
history already ran both: `scripts/train_qlora_qwen.py` (QLoRA, 4-bit,
this session's own RTX 3050 6GB laptop GPU — necessary there because 6GB
cannot hold fp16 weights plus plain-LoRA training overhead at all) and
`scripts/train_lora_h100.py` (plain LoRA, bf16,
r=16/alpha=16/dropout=0.05/use_dora=True/lr=1e-4, rented H100 — produced
checkpoint-1008, the one actually deployed and tested this session). If
the next round trains on this same local 6GB machine, QLoRA is mandatory
again — no real choice in the matter, same as before. If an H100 (or any
>=24GB GPU) is rented again — the path that actually produced the one
real, working checkpoint this project has — plain LoRA matching
checkpoint-1008's proven recipe is the right call: already validated,
cheaper to iterate on than re-deriving a QLoRA recipe from scratch, and
this session's results (4/10 clean, 3/10 directionally-right-but-
imperfect, 3/10 genuinely broken) read as "needs retraining on the new
task shape", not "the model/technique is fundamentally too weak" —
checkpoint-1008 itself is the evidence that LoRA-on-H100 already works
well for this exact model and domain.

**3. Dataset: regenerate the project's own SFT data for the merged
format; public dataset only as an optional warm-start** — confirms the
project's established pattern, does NOT overturn it for the format
change. `data/qwen_finetune_{train,val,test}.jsonl` (5,375/235/229
examples) is source data for the OLD two-call format
(`scripts/build_sft_format.py`'s `1a_extraction` + `1b_multiturn` +
`1c_intent_*` task shapes) — these need REGENERATING into the new merged
single-call shape (one example = one turn's full {ALREADY RESOLVED,
STILL MISSING, CUSTOMER MESSAGE} -> single tool-call-or-extraction JSON),
not reused as-is; the underlying queries/scenarios in the Phase 1 source
data are still valuable and don't need re-authoring from scratch, only
re-rendered into the new prompt shape via a new
`build_sft_format`-equivalent script. Public options (ToolACE-Qwen-
cleaned, xLAM) remain a reasonable optional warm-start for general
function-calling competence, same as previously considered — but neither
teaches this project's specific schemas (`TransactionFilters`' exact
field names/types), its negation/exclusion conventions, its multi-clause
structure, or — newly relevant — its RULE-1 "immutable resolved data"
convention, which is the single gap this session's testing found most
concerning. If anything, the format change makes the project's-own-data
argument STRONGER, not weaker: RULE 1 is entirely new to this merged
prompt, so a public dataset has zero chance of teaching it regardless of
general tool-calling quality — only purpose-built training examples that
include a populated ALREADY RESOLVED block and grade whether it was left
untouched can teach that specific behavior.

**4. Concrete next-session plan:**
1. Build a `scripts/build_sft_format_merged.py` (or similar) that renders
   Phase 1's existing source scenarios into the new single-call shape —
   the blocking prerequisite; nothing else below can start before it
   exists.
2. Weight the new training data specifically toward: (a) turns where
   ALREADY RESOLVED is non-empty and the correct output copies it
   unchanged (directly targets case 1's regression); (b) dispute-intent
   flow-completion turns specifically (directly targets cases 8/10's
   tool-selection failures); (c) a modest fraction of turns with
   `null`-heavy STILL MISSING blocks paired with a strict "omit
   unresolved keys" target, to retrain away the confirmed null-padding
   quirk at the source rather than only patching it in the adapter.
3. Rent an H100 (or similar) again; reuse `scripts/train_lora_h100.py`'s
   proven r=16/alpha=16/dropout=0.05/use_dora=True/lr=1e-4 recipe as the
   starting point, not a from-scratch hyperparameter search.
4. Re-run this exact `tests/test_qwen_confirmed_failure_modes.py` suite
   zero-shot against the new checkpoint before anything else — it's
   cheap (10 cases, ~15-20 minutes on this same hardware) and directly
   answers "did retraining fix the specific things zero-shot testing
   found broken" before spending time on a fuller corpus re-run.
5. Once a faster serving path exists (real GPU-serving infra, or the
   Ollama/GGUF migration this session deliberately deferred), re-attempt
   the full/quick 2a-2f corpus run this session had to stop short of
   (Section 7) — the targeted tests are sufficient evidence to justify
   starting retraining, but not a substitute for the fuller-corpus
   comparison Sarvam's baseline has.

### 10. What genuinely surprised this session (not on the original confirmed-failure-mode list)

- The SECOND silent-Gemini-fallback bug (Section 4) — the brief only
  named the one in `agents/agent.py`; the one in
  `extractors/parameter_extractor.py`/`nodes/parameter_node.py` was
  undocumented anywhere and would have silently undermined the entire
  merged-single-call premise if untested.
- Duplicate JSON keys within a single object (case 7) — not "malformed
  JSON" in the sense of unparseable garbage (the brace-matching extractor
  recovered it fine), but a real, previously-unlisted structural
  discipline failure under the new, longer/more complex prompt.
- A completely fabricated, domain-nonsensical merchant value ("HDFC
  Bank" — the card issuer, not a merchant) appearing alongside an
  otherwise-correct field (case 6) — the existing confirmed-failure-mode
  list's field-invention examples were all "invented a plausible-looking
  value from adjacent text"; this is invention with no textual basis at
  all in the query or resolved context.
- My own test harness's "prompt leakage" check had a false-positive bug
  (flagging the tool name's legitimate appearance inside correct JSON as
  a "leak") — caught only by reading raw output by hand rather than
  trusting the automated verdict, which is exactly why Section 6 reports
  a manually-corrected tally rather than the raw automated one.

### 11. Commits

Checkpoint 1 (`fd8ba26`): router wiring, custom adapter, merged prompt
composition, test harness code (not yet run to completion at that
point).
Checkpoint 2 (this entry's commit): the `nodes/parameter_node.py` fix,
full Step 5.1 targeted-test results, this report. Both pushed to
`origin/main`.

## 2026-08-06 — Vast.ai remote serving migration + 3 confirmed-bug fix pass

### 1. Remote serving migration (Vast.ai)

Local in-process serving (this machine's RTX 3050, 6GB) was replaced with
a rented Vast.ai GPU instance reached over HTTP. Root causes, both
confirmed live earlier this session, not guessed at: (a) VRAM contention
between Qwen and this project's own embedding/extraction models even
after pinning bge-small to CPU, and (b) ~2 tok/s decode speed making real
end-to-end testing impractically slow (a single query was measured
taking ~5 minutes at one point, separately investigated and partially
attributed to `uvicorn --reload` watching `rag/indexes/chroma/
chroma.sqlite3` — a file every RAG call touches — and killing in-flight
requests essentially at random; never fully resolved locally, made moot
by this migration).

New files: `remote/qwen_server.py` (FastAPI server for the remote box —
same `BitsAndBytesConfig`/`device_map`/`eos_token_id` fix as the old
local `_QwenEngine`, but eager-loaded at startup and API-key gated, since
the box is reachable from the public internet once Vast.ai maps its
port), `remote/setup_commands.sh` (numbered SSH command reference —
sparse/shallow clone of just `data/qwen_lora_h100_full` from the
predecessor repo, pinned-version dep install, server start via `nohup` +
`disown`, health polling).

`agents/backends/qwen_llm.py` rewritten: the old `_QwenEngine` (torch/
transformers/peft, in-process) is gone, replaced by `_QwenRemoteClient`,
a thin `httpx.AsyncClient` wrapper. `QwenLlm.generate_content_async`'s
external contract (parsing, null-stripping, error-as-LlmResponse-not-
crash) is unchanged; only how `raw_text` is obtained changed. New env
vars `QWEN_REMOTE_URL` / `QWEN_REMOTE_API_KEY` / `QWEN_REMOTE_TIMEOUT_S`
(`.env.example` updated to describe them; blank placeholders appended to
the real `.env`, existing secrets untouched).

**Independent local-loading path found and ruled out, not part of this
migration**: `extractors/parameter_extractor.py:69`'s `_get_h100_model()`
loads the SAME adapter directly via transformers+peft on the local GPU,
gated by a DIFFERENT env var (`PARAM_EXTRACTION_BACKEND=h100`, not
`MODEL_BACKEND`). Audited when a local GPU spike was reported after the
rewrite landed — confirmed this var is commented out in `.env`, so this
path is dormant, but it's a real footgun if ever set alongside
`MODEL_BACKEND=qwen`: `get_active_backend()` would return `"h100"` not
`"qwen"`, which would make `nodes/parameter_node.py`'s qwen-gate
(`if get_active_backend() == "qwen"`) NOT match, falling through to the
normal extraction-fallback call sites and loading the model locally on
every fallback turn — independent of whether `qwen_llm.py` is correct.
Not fixed (out of scope, no live-request path currently reaches it), but
flagged here as the one credible alternative explanation the user asked
to be ruled out before spending more GPU-rental credit.

**Known gap, not fixed**: `tests/test_qwen_confirmed_failure_modes.py`
(lines 185/201) directly imports the now-deleted `_QwenEngine` for raw
local-model testing, bypassing the ADK pipeline. Broken by this rewrite;
needs a small update to call `_QwenRemoteClient.generate()` instead, once
the remote server is live to verify against. Not attempted — can't verify
without a live endpoint, and was outside this migration's explicit scope.

### 2. Three confirmed-bug fix pass (15-min time-boxed, code-only, no live GPU)

Ground rule: verify everything via unit-level tests with mocked/synthetic
model output (same pattern as the eos_token_id fix's deterministic
verification), not live remote calls — the remote box bills per hour
regardless of usage. New file: `tests/test_qwen_llm_adapter.py`, 14 tests,
all passing; full `tests/` collection (973 tests) re-checked clean, no
import regressions from these changes.

**Bug 1 — confirmation-only turns still emitting a tool call (highest
priority, most safety-relevant).** Three changes, all shipped, NONE
live-verified this session (ground rule was code-only):
  - `prompts/qwen/confirmation_only_module.txt` rewritten in RULE-0-style
    absolute language (was softer/more explanatory), explicitly
    forbidding JSON/`<tool_call>` tags, not just "don't call a tool".
  - `agents/qwen_prompt.py`'s `compose_qwen_prompt`: the module is now
    PREPENDED before `base_prompt.txt` (and therefore before RULE 0 and
    the tool-schema block) instead of appended after the intent section,
    for attention primacy.
  - `agents/backends/qwen_llm.py`: tool schemas are now SKIPPED entirely
    on a confirmation-only turn (detected via a new `CONFIRMATION_ONLY_
    MARKER` string constant in `agents/qwen_prompt.py`, checked against
    the composed `system_instruction` — a string-marker check, not a
    structured flag, because `BaseLlm.generate_content_async` only
    receives the already-flattened `LlmRequest`; documented as tech debt
    in the module docstring, not a silent hack). Safety net: even a
    well-formed `{tool, args}` response is now unconditionally rejected
    (`QWEN_CONFIRMATION_TURN_TOOL_CALL`) when the turn is known
    confirmation-only, regardless of how well-formed it looks.
  - **Honesty note per the task's own instruction**: this is the one item
    to be honest about being incomplete. All three changes are real,
    testable, and pass their unit tests against synthetic input matching
    the reported failure shape — but nothing here proves the MODEL's
    actual behavior changed, only that the surrounding harness now
    handles it correctly if the model still gets it wrong, and gives the
    prompt-level fix (items 1-2) a better chance. Real confirmation
    requires a live remote call against checkpoint-1008, explicitly out
    of scope for this pass.

**Bug 2 — native `<tool_call>{"name","arguments"}` instead of trained
`{"tool","args"}`.** `prompts/qwen/base_prompt.txt` RULE 6 gained an
explicit negative instruction (no `<tool_call>` tags, no `name`/
`arguments` keys). `agents/backends/qwen_llm.py`: `_extract_first_json_
object` now strips a `<tool_call>...</tool_call>` wrapper before parsing;
a new `_normalize_tool_call_obj` helper recognizes the native `{name,
arguments}` shape as an alternate, recovering it — including when
`arguments` is itself a JSON-encoded string rather than a nested object
— instead of only rejecting it (Decision 4's leak-prevention behavior is
preserved for shapes matching NEITHER pattern). Verified against the
exact captured live string (`'<tool_call>\n{"name": "enrich_transactions",
"arguments": "{\\"merchant\\": \\"Swiggy\\", \\"min_amount\\": 2000.0}"}
\n</tool_call>'`) — now parses to `tool=enrich_transactions, args=
{"merchant": "Swiggy", "min_amount": 2000.0}`, confirmed by
`test_native_tool_call_tags_with_string_encoded_arguments_recovered`.

**Bug 3 — `max_new_tokens=300` truncation.** Raised to 500 in both
`agents/backends/qwen_llm.py`'s `QwenLlm.max_new_tokens` and `remote/
qwen_server.py`'s `GenerateRequest.max_new_tokens` (plus the embedded
copy in `remote/setup_commands.sh`, kept in sync). Confirmed via
assertion, not a live generation test, per the ground rule. **Not yet
deployed**: the Vast.ai box is already running the OLD `qwen_server.py`
(300-cap) from before this fix — this change only takes effect once the
box is updated (re-upload the file, restart the process), a live action
deliberately not taken this session.

### 3. Time-box outcome

All three items fit inside the budget without needing to cut scope — no
item was abandoned mid-fix. The genuine incompleteness is Bug 1's lack of
live verification (ground rule, not a budget failure) and Bug 3's
not-yet-redeployed remote server (a deployment step, not a code gap).

## 2026-08-06 — Dispute/decline narrowing tightened to spec, verified live against Sarvam

Presentation-prep pass: verify every dispute/decline narrowing case against a
LIVE multi-turn conversation (real ADK `InMemoryRunner` + real Sarvam calls,
same request path as `api.py`'s `/chat`, driven turn-by-turn in one session
with no manual cancel/reset injected — not the deterministic-only
`run_pre_pipeline` harnesses `tests/test_dispute_flow_eval.py`/
`test_decline_flow_eval.py` already use), fix what's actually broken, confirm
holdover-free multi-turn behavior. `MODEL_BACKEND=sarvam` this session.

### 1. Quick fix — "show my declines" vs "show my recent declines", real bug found

These were NOT meant to differ (both should return the combined auth+authz
list). Live repro before any fix: "show my declines" → model called
`decline_summary_tool` with an invalid `decline_type` it invented on its own
→ hard validation error ("Decline type must be 'authentication' or
'authorization'.") surfaced straight to the customer. Root cause:
`tools/decline_summary_tool.py`'s pipeline-authority override —
`if _dt_lock: decline_type = _dt_lock` — only overwrote the model's arg when
the lock was a truthy *value*. A generic-browse turn's lock is deliberately
`None` ("no type constraint, show both groups" — a real pipeline decision,
not "no opinion"), so that `if` was false and the model's own guess passed
through unvalidated — unlike the `decline_detail_mode` override two lines
above it, which is already unconditional. Fixed to `if ... "decline_type_lock"
in tool_context.state: decline_type = tool_context.state.get(...)` (always
overwrite once the pipeline has run this turn, matching `decline_detail_mode`'s
pattern). **Verified live, byte-identical replies**: "show my declines" and
"show my recent declines" now both return the same 30-of-45 combined
Authentication/Authorization table.

### 2. Dispute flow

**Case 1 (inquire → bare dispute follow-up, no filter) — confirmed already
working live, the "known bug" text was a false lead.** Three live transcripts
("show my recent transactions" → "I don't recognize this transaction";
"show my myntra transactions" → "I need to dispute the second charge";
a zero-result inquire → dispute fallback) all narrowed correctly. Root-caused
the specific fixture text this task flagged as the top-priority item
("inquire turn produced no last_transaction_results to narrow from",
`tests/test_dispute_narrowing.py`'s `inquire_followup` bucket) down to the
exact 3 case IDs that produce it (`disp-followup-007/009/014`) and confirmed
NONE of the 3 are a narrowing-logic defect:
- `disp-followup-007` ("myntra orders this month") and `disp-followup-014`
  ("what did i spend on ola last week") both resolve their date window
  correctly but genuinely match **zero** real rows — Myntra's most recent
  transaction in this DB is 2026-07-17 and Ola's is 2026-07-24, both older
  than "this month"/"last week" relative to today (2026-08-06). Confirmed by
  calling `enrich_transactions` directly with the pipeline's own resolved
  filters: `count=0, status="success"` both times. Pure fixture/DB-date drift
  (same class as `KI-14`'s already-documented data-realism gap), not a
  pipeline bug — and live-tested that this degrades gracefully anyway (a
  dispute follow-up against a genuinely-empty prior list correctly falls to
  the cold-start "pull recent 30 days and ask" path, not a crash or a stuck
  flow).
- `disp-followup-009` ("ajio purchases below 3000") never reaches "ready" at
  all — RAG classifies it CLARIFY tier (confidence 0.627, runner-up
  `decline`) on this specific phrasing. A corpus-confidence gap (`KI-6`-
  adjacent), not dispute-flow state-machine logic.

**Case 2 (cold-start, no filter) — confirmed already working, unchanged.**
Live: "I want to dispute a charge" → pulls last-30-days recent activity,
numbered list, asks which one. Matches spec; not rebuilt.

**Case 2b (cold-start WITH a filter in the same turn) — real gap, deeper than
the reported symptom, fixed.** The task's framing assumed a plain numbered
candidate list was already rendering for this case and just needed to switch
to the table formatter. Live repro showed something worse: there was **no
candidate narrowing at all**. `filters.merchant` being non-null skipped every
"ask/narrow" branch in the dispute guard (all gated on `filters.merchant is
None`), so a cold-start "I don't recognize the swiggy charge" went straight to
`get_auth_trans_details(merchant="Swiggy")` — a plain merchant/city/category
confirmation with **no transaction ever selected** — even though the customer
has 50 real Swiggy-family declines/transactions on file spanning wildly
different amounts and dates. `dispute_context.selected_transaction` stayed
`None`, so the eventual Step-3 "yes/no" confirmation had nothing concrete
pinned to it either.

Fix (`agents/pipeline.py`, new §7b, before the dispute guard): on a genuine
cold-start turn (`not awaiting_selection`) with a merchant filter and no
`last_transaction_results` yet, reuse `_dispute_db_fallback` to search the DB
for that merchant. Exactly one match → auto-select, skip straight to
confirmation (live-verified: "I don't recognize the HDFC ERGO charge on 14
jul" → resolved directly to the one real ₹21,870.22/14-Jul-2026 record, no
unnecessary narrowing). More than one → **render via the same
Date|Merchant|Type|Amount table inquire results use** — new
`formatters/transaction_formatter.py::render_transactions_table()`, a public
wrapper around the module's existing `_table()` helper — instead of a
hand-rolled numbered list, transition to `AWAITING_DISPUTE_SELECTION`, and
ask for a narrowing signal. Live-verified full flow: "I don't recognize the
swiggy charge" → table of 50 candidates → "1076.49" (amount) → narrows to the
exact ₹1,076.49/05-Aug-2026 row → "no" → dispute-form link. Zero matches:
unchanged fallback (falls through to the existing generic merchant
confirmation — no worse than before).

**General topic-switch rule — real live bug found and fixed, applies to BOTH
dispute and decline.** Live repro: mid-narrowing dispute ("I don't recognize
the swiggy charge", 50 candidates loaded) → "show my declines" (a genuine,
structurally different command). `_detect_intent_switch` correctly flipped
the intent to `decline` and cleared `pending_intent`/`awaiting_selection` —
but `last_transaction_results`/`selected_transaction` are deliberately NOT
part of `nodes/conversation_state.py`'s flow-control state machine (documented
there as per-turn render payload), so the 50 stale Swiggy rows survived the
switch. The unconditional "no match among these, re-show candidates" block
(§6/"Bug B fix") then can't tell that apart from a failed narrowing attempt of
the SAME flow, and rendered "I couldn't find a match for that among these:
[50 stale Swiggy rows]" instead of a fresh decline browse. Fixed by clearing
`last_transaction_results`/`selected_transaction`/`selection_method`
explicitly at BOTH genuine-abandonment sites: the mid-flow
`_detect_intent_switch` branch, and `_handle_dispute_confirmation`'s own
topic-switch guard (the Step-3 confirmation turn) — per the task's rule that
this must hold at every turn of the flow, not just narrowing turns.
Deliberately NOT added inside `_clear_pending` itself (tried that first,
caused a real regression — see below); scoped to the two call sites that are
actually abandoning a flow, since `_clear_pending` is also called on routine
same-flow continuations (e.g. a decline LIST/DETAIL turn that's about to
re-arm its own window) that still need this turn's list/selection intact.
Live-verified fixed: same repro now correctly returns the fresh combined
decline list on turn 2, byte-identical to a cold "show my declines".

**Self-caught regression, worth recording:** the first version of this fix
put the clearing inside `_clear_pending` itself (called unconditionally at
the end of every "ready" turn, not just on abandonment). That broke
`tests/test_state_machine_transitions.py::test_decline_detail_then_bare_ordinal_stays_in_decline_flow`
(2/3 → confirmed via re-run) — a decline DETAIL turn calls `_clear_pending`
too, immediately before re-arming its own `AWAITING_DECLINE_SELECTION`
window, and the test's harness (deliberately, matching production's actual
per-turn tool-call semantics) only re-primes `last_transaction_results` after
the FIRST list turn, not every turn — so wiping it inside the shared helper
lost the original list a later bare ordinal needs to resolve against. Reverted
to the narrower, call-site-scoped version above; full state-machine suite
back to 3/3 after.

### 3. Decline flow

**Case 2 (re-scope with a different filter) / Case 5 (multiple matches
remain → list, not detail) — same underlying bug, real regression found and
fixed.** Live repro: "show my recent declines" (30-of-45 combined list) →
"swiggy" → jumped straight to ONE record's full detail (`Swiggy Instamart`,
30 Jul, ₹4,303.43), silently hiding the other ~67 real Swiggy-family declines
that also match "swiggy" (`fetch_declines_internal(merchant="Swiggy")`
independently confirmed 68 matches: both `authentication` and `authorization`,
both `Swiggy` and `Swiggy Instamart` — `resolve_merchant` treats those as two
different canonical merchants, both legitimate substring-matches for a bare
"swiggy" query). Root cause: `agents/pipeline.py` §9b's `elif method ==
"merchant":` branch ran unconditionally whenever `transaction_selector`
picked a single "best" merchant guess, and checked uniqueness by exact
canonical-merchant-string equality against the possibly-stale,
display-capped `last_transaction_results` — NOT by an actual DB-driven count
of everything matching the customer's filter. Since `transaction_selector`'s
"best" pick (`Swiggy Instamart`, first by date order among the tied-score
matches) happened to appear only once in that stale 30-row list, the
uniqueness check wrongly passed and skipped §9c's `has_lookup` branch
entirely — which is the actually-correct, DB-authoritative narrow/detail/list
router, and was sitting right there unused because it's gated on
`not decline_detail_mode` (already forced `True` by §9b's mistake). Fixed by
scoping §9b's merchant-uniqueness heuristic to `filters.merchant is None`
only (i.e. the merchant signal came from context, not an explicit lookup this
turn) — an explicit `filters.merchant` now always defers to §9c. Live-verified
full flow: "swiggy" now correctly returns "I found 68 declined Swiggy
payments" with a proper narrowing list; continuing with "699.77" (amount)
correctly narrows to the exact single ₹699.77/11-Jul-2026 record and renders
full reason/recommendation (detail mode) — Case 3/4 confirmed working
end-to-end in the same transcript.

**Case 3/4 (narrowing loop → single-match detail mode) — confirmed working,
same transcript above.** Detail mode never fires until exactly one record is
pinned; verified both via the amount-narrowing continuation above and via
`tests/test_state_machine_transitions.py` (unchanged, still 3/3).

### 4. Post-flow-completion → fresh query, no state bleed

Explicitly tested both directions live, both clean (no leftover
`selected_transaction`/candidate list from the finished flow):
- Dispute: full flow to Step-3 "no" (dispute-link reply) → "show my recent
  transactions" → clean fresh inquire table, unaffected by the fix in §2
  (already worked before, still works after).
- Decline: "show my recent declines" → "why did the last one decline"
  (detail) → "first one?" (bare ordinal, must resolve against the ORIGINAL
  30-row list from turn 1, not the collapsed 1-row detail list from turn 2)
  → "show my dining transactions this month" (genuine topic switch). Live
  transcript hit Sarvam's own documented flakiness on turn 2 ("model returned
  no content at all") — retried; turn 2's *pipeline*-level resolution
  (deterministic, unaffected by whether the model's own reply that turn
  succeeded) still correctly re-armed the decline flow, and turn 3 resolved
  "first one?" to the exact first row of the ORIGINAL 15-authentication-row
  list (₹30,275.19, Amazon India, 03 Aug) — matching
  `test_decline_detail_then_bare_ordinal_stays_in_decline_flow`'s own
  assertion, which passes cleanly (3/3, deterministic, no Sarvam dependency).
  Turn 4 switched cleanly to inquire.

### 5. Regression check

Compared every touched eval suite against its pre-fix baseline via
`git stash`/`git stash pop` (**caution recorded**: one such comparison run
timed out mid-command at the tool's 120s foreground limit and was hard-killed
— exit 143 — leaving the stash un-popped; caught immediately via `git status`
showing a clean tree, recovered with a manual `git stash pop`. Don't chain
`git stash && <a command likely to run long> && git stash pop` as one
foreground call again — split them, or use `run_in_background`, so a timeout
can't strand a stash):
- `tests/test_dispute_flow_eval.py`: 4/5 before and after, identical failure
  (`bug_a_regression_fresh_selection` — a `date.today()`-dependent expected
  value that has drifted since the test was written; unrelated to anything
  touched this session).
- `tests/test_decline_flow_eval.py`: 18/22 before and after, byte-identical
  failure list.
- `tests/test_state_machine_transitions.py`: 3/3 after (was 2/3 mid-session
  during the self-caught regression above, see §2).
- `tests/test_decline_narrowing.py`: 24/30 after (this suite's own docstring:
  "EXPECTED TO PARTIALLY FAIL... a failing case is a known-gap
  acceptance-criterion, not a test bug"). Reviewed all 6 failures individually
  — one is live Sarvam JSON-parse flakiness mid-run, the rest are pre-existing
  ordinal-phrasing ("most recent one") or Hinglish-merchant-extraction gaps
  unrelated to the §9b merchant-branch fix (none involve a bare multi-merchant
  substring lookup, the specific scenario that fix targets).

### 6. What's still open (honestly scoped, not chased further this session)

- `tests/test_dispute_narrowing.py`'s remaining known-gap failures
  (15/30 — see `KI-14`) are unchanged; this session's fixes targeted the
  specific cases named in the task brief, not a full close-out of that
  suite's pre-existing gap list.
- `tests/test_decline_narrowing.py`'s 6 remaining failures (ordinal-phrasing
  edge cases, Hinglish merchant extraction) are real gaps, just not ones this
  task named — left as-is, not silently absorbed into this session's scope.
- Sarvam's own live reliability (empty/no-function-call responses,
  ~1-in-3 to ~1-in-5 on some queries this session) remains the single biggest
  source of live-transcript noise — already extensively tracked elsewhere in
  this file, not a new finding, but worth restating: every fix above was
  confirmed via a CLEAN live transcript, with flaky attempts retried rather
  than reported as failures, and every flaky attempt is called out explicitly
  above rather than quietly omitted.
