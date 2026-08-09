# KNOWN_ISSUES.md

Live, current-state tracker of open issues in this project. `DECISIONS.md`
is the append-only historical/rationale log (why something was built or
fixed a given way); this file is where an open issue's *current* status
lives so it doesn't have to be re-derived by reading the whole history.
Same split the predecessor project (`transaction_agent`) used.

This file did not exist in this repo until now. The migration brief for
this restart (see `DECISIONS.md` #1/#6) deliberately did NOT carry the
predecessor project's `KNOWN_ISSUES.md` over wholesale — its still-open
items were distilled into `DECISIONS.md`'s "Current-state summary"
instead (KI-6, 7, 9, 10, 11, 12, 13 below are those, carried forward
verbatim except where corrected below with what's changed since). Several
source files in this repo (`extractors/fast_param_extractor.py`,
`extractors/schema.py`, `tests/test_e2e_resolution.py`) still have
inline comments citing `KI-1`/`KI-2` — those were copied forward
unchanged as part of the "copy code unchanged" migration rule, are
self-explanatory in their own context, and were never part of the
distilled open-items list; there is no entry for them here or in
`DECISIONS.md`.

Numbering continues from the predecessor project's scheme (highest
carried-forward number was KI-13).

---

## Open

- **KI-6**: RAG robustness eval sits at 74.4% actionable against an
  uncalibrated-for-current-corpus 0.78 floor — an open question for
  whoever owns the RAG classifier's quality bar, not resolved by the
  migration or by tonight's hardening pass.
- **KI-7**: no CI of any kind exists (no `.github/`, no pre-commit, no
  Makefile) — every `pytest` assertion in this project has only ever run
  when a human (or an agent acting as one) typed the command by hand.
  Still true.
- **KI-9**: a filterless decline query's ~50% deflection-to-generic-reply
  rate was measured against Gemini and never re-verified against a small
  local model, which is generally *more* prone to this failure, not less.
  Directly relevant to the new Qwen merged prompt once it exists — worth
  an explicit test case then.
- **KI-10** *(updated 2026-08-05, second time)*: originally "Qwen
  dispute-safety check is 12/18 cases done (6 swiggy-opener cases never
  run)." `tests/test_disputes.py` was later rebuilt into a full 18-case
  live dispute-ownership-affirmation suite (18/18 passing) — see
  `DECISIONS.md`'s Task 4 writeup — but that suite has still only ever
  run against Sarvam, not Qwen; `test_disputes.py` itself was not
  re-run against Qwen this session. What DID get tested against Qwen
  this session (`agents/backends/qwen_llm.py` + the merged prompt now
  exist, see `DECISIONS.md`'s Qwen wiring entry) is 2 targeted,
  dispute-flow-completion cases from
  `tests/test_qwen_confirmed_failure_modes.py`, and **both failed**:
  one picked the wrong tool (`enrich_transactions` instead of
  `get_auth_trans_details`) for an unambiguous "I want to dispute a
  charge" opener, the other stayed on `enrich_transactions` despite
  clear "I don't recognize this charge, it wasn't me" wording that
  should have overridden RAG's guess via the intent-confidence module.
  **Re-scoped, not closed**: `test_disputes.py`'s full 18-case suite
  still needs a real run against `MODEL_BACKEND=qwen` (not attempted
  this session — see that entry's Section 7 for why: measured ~6-7hr
  wall-clock for a full corpus pass on this machine's local GPU serving
  path made it impractical this session, an explicit scope decision, not
  an oversight). Until that run happens, treat Qwen's dispute-flow
  reliability as a confirmed gap on a small sample, not yet verified at
  the same scale as Sarvam's 18/18.
- **KI-11**: two independent, philosophically different corpus builders
  (`rag/build_corpus.py`, `rag/corpus_generator.py`) both still exist with
  no documented "this one is authoritative" decision. Unresolved.
- **KI-12** *(updated 2026-08-05)*: originally "`tests/test_transactions.py`,
  `test_declines.py`, `test_disputes.py` are genuinely 0 bytes."
  `test_disputes.py` is **no longer part of this issue** — rebuilt into
  real coverage (see KI-10 above). `tests/test_transactions.py` and
  `tests/test_declines.py` are still genuinely 0 bytes, still carried
  forward as a visible reminder of the gap rather than silently dropped.
- **KI-13**: three accepted, documented CLARIFY-tier side effects from
  corpus growth (decline/dispute lexical boundary) — no actionable-tier
  misroutes, left as-is.
- **KI-14** *(new, 2026-08-05)*: 9 of `tests/test_dispute_narrowing.py`'s
  30 cases (2d suite) fail with no root cause traced yet, and are
  **confirmed stable/reproducible, not flaky** — re-run 3x each on
  2026-08-05 with identical results every time (`DECISIONS.md`'s
  post-close verification entry). All fail the same shape of assertion:
  amount/date narrowing doesn't resolve `selected_transaction` against
  the currently-loaded candidate list. Case IDs:
  - `disp-cold-002` — "there's a charge I never made" → "amazon" → "the
    amount was around 1500"
  - `disp-cold-013` — "idk what this charge is on my card, feels off" →
    "ola" → "second last one"
  - `disp-cold-014` — "this transaction looks fishy to me..." →
    "reliance digital" → "the 1500 one"
  - `disp-cold-015` — "mujhe lagta hai koi fraud..." → "dominos" → "abhi
    jo dikha uska pehla wala"
  - `disp-followup-004` — "show my netflix payments" → "that one wasn't
    me, dispute it"
  - `disp-followup-008` — "show me starbucks transactions" → "i dont
    recognize the most recent one, please dispute"
  - `disp-followup-012` — "mera dominos ka order dikhao" → "usme se last
    wala maine order nahi kiya tha"
  - `disp-followup-013` — "show my recent transactions" → "i want to
    dispute the swiggy one"
  - `disp-followup-015` — "show me my apollo pharmacy purchases" →
    "dispute the one from around 500 rupees"

  Plausibly a mix of genuine data-realism (the gap-filled DB simply
  doesn't have a transaction matching the stated amount/ordinal — same
  class as `disp-cold-002`, empirically checked: none of the customer's
  real transactions for that merchant fall within the amount-matching
  tolerance band) and further narrowing-logic gaps not yet isolated.
  Explicitly NOT guessed at further tonight — flagged as the concrete
  next investigation target. Two adjacent, already-root-caused items from
  the same investigation are tracked separately, not folded into this
  one: the intent-misclassification cascade on vague cold-start openers
  (`disp-cold-006`, `disp-cold-010`, `disp-followup-009`) and a
  newly-found Hinglish-ordinal vocabulary gap (`disp-followup-006`) — see
  `DECISIONS.md`'s 2026-08-05 hardening-pass entries for both.
- **KI-15** *(new, 2026-08-06, root-caused and closed as "not a pipeline
  bug")*: `tests/test_dispute_narrowing.py`'s `inquire_followup` bucket has
  3 cases (`disp-followup-007`, `009`, `014` — a DIFFERENT set from
  `KI-14`'s 9 above, distinguishable by their own fail-reason text: "inquire
  turn produced no last_transaction_results to narrow from", not KI-14's
  "amount/date narrowing doesn't resolve") that were flagged as a
  possible dispute-flow state-machine defect. Live-verified this is NOT
  a narrowing-logic bug: `disp-followup-007` ("myntra orders this month")
  and `disp-followup-014` ("what did i spend on ola last week") both
  genuinely match zero DB rows for their resolved date window (Myntra's
  most recent transaction here is 2026-07-17, Ola's is 2026-07-24, both
  older than "this month"/"last week" relative to the session's current
  date) — pure fixture/DB-date drift, and confirmed the flow degrades
  gracefully anyway (falls to the cold-start "recent 30 days" prompt, not
  stuck or crashed). `disp-followup-009` ("ajio purchases below 3000")
  never reaches "ready" — RAG classifies it CLARIFY tier (confidence
  0.627), a corpus-confidence gap (`KI-6`-adjacent), not dispute-flow
  logic. Three separate live multi-turn transcripts (bare "I don't
  recognize this transaction", an ordinal follow-up, and a zero-result
  inquire fallback) all confirmed the ACTUAL narrowing mechanism works
  correctly when real data exists to narrow against — see `DECISIONS.md`'s
  2026-08-06 entry for the transcripts. Left open only in the sense that
  the fixture's date-window queries will keep failing as "today" advances
  further past these merchants' most recent DB rows — a data-freshness
  issue, not tracked as an actionable code fix.
