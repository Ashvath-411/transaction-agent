"""
Dispute-flow eval — DETERMINISTIC, pre-model (no Gemini calls).

Covers Bug 8 (dispute_context never populated on the same-merchant-dedup
ambiguity path, so a later turn's _dispute_db_fallback(known_merchant=...) had
nothing to search with) plus regression coverage for two bugs fixed earlier
this session:

  Bug A — dispute_context freshness: a mid-flow ordinal selection ("the
          second one") must be reflected in the Step-3 confirmation turn's
          dispute_context, not a stale snapshot from dispute-open.
  Bug B — silent wrong-candidate pick: a date/month signal that matches
          NEITHER the loaded candidates NOR any real DB data for the known
          merchant must cleanly say "couldn't find a match" and re-show the
          original candidates, never silently substitute an unrelated record.

Every case drives agents.pipeline.run_pre_pipeline directly across a
multi-turn conversation sharing one state dict, mirroring the style of
tests/test_decline_flow_eval.py.

Run red/green table:   python -m tests.test_dispute_flow_eval
Pytest (green gate):   pytest tests/test_dispute_flow_eval.py -q
"""
from __future__ import annotations


class _Ctx:
    """Minimal ToolContext stand-in with a plain-dict state (get/set/contains)."""
    def __init__(self, state):
        self.state = state
        class _A:
            skip_summarization = False
        self.actions = _A()


def _turn(query, state):
    from agents.pipeline import run_pre_pipeline
    return run_pre_pipeline(query=query, tool_context=_Ctx(state))


# ---------------------------------------------------------------------------
# Case 1 — Bug 8: ambiguity-clarify path -> month-only fallback turn
# ---------------------------------------------------------------------------

def check_bug8_ambiguity_then_month_fallback():
    state = {}
    _turn("I don't recognize a charge", state)
    r2 = _turn("swiggy", state)
    r3 = _turn("no dec 2025", state)

    reasons = []
    if r2.get("status") != "clarify":
        reasons.append(f"turn2 status={r2.get('status')!r}, expected clarify")
    if (state.get("dispute_context") or {}).get("merchant") != "Swiggy":
        reasons.append(
            f"dispute_context merchant after turn2 = "
            f"{(state.get('dispute_context') or {}).get('merchant')!r}, expected 'Swiggy' "
            f"(dispute_context must be populated on the ambiguity path)"
        )
    if r3.get("status") != "clarify":
        reasons.append(f"turn3 status={r3.get('status')!r}, expected clarify")
    msg3 = r3.get("message", "") or ""
    if msg3.startswith("I couldn't find a match"):
        reasons.append("turn3 repeated the deflection message instead of finding Dec-2025 data")
    results = state.get("last_transaction_results", []) or []
    if len(results) == 0:
        reasons.append("turn3 last_transaction_results is empty — Dec-2025 Swiggy data not found")
    non_dec2025_swiggy = [
        t for t in results
        if not (str(t.get("transaction_date", "")).startswith("2025-12"))
    ]
    if non_dec2025_swiggy:
        reasons.append(
            f"turn3 last_transaction_results contains non-Dec-2025 records: {non_dec2025_swiggy[:2]}"
        )
    non_swiggy = [
        t for t in results
        if "swiggy" not in (t.get("transaction_description", "") or "").lower()
    ]
    if non_swiggy:
        reasons.append(f"turn3 last_transaction_results contains non-Swiggy records: {non_swiggy[:2]}")
    return (len(reasons) == 0), reasons, {"turn3_result_count": len(results), "turn3_message": msg3[:120]}


# ---------------------------------------------------------------------------
# Case 2 — Bug A regression: freshness of dispute_context at Step-3
# ---------------------------------------------------------------------------

def check_bug_a_regression_fresh_selection():
    state = {}
    _turn("I don't recognize a charge", state)
    _turn("swiggy", state)
    r3 = _turn("the second one", state)
    r4 = _turn("I don't recognize this charge", state)

    reasons = []
    if r3.get("status") != "ready":
        reasons.append(f"turn3 (ordinal selection) status={r3.get('status')!r}, expected ready")
    sel = r3.get("selected_transaction") or {}
    if sel.get("amount") != 1053.25:
        reasons.append(f"turn3 selected_transaction amount={sel.get('amount')!r}, expected 1053.25 (2nd Swiggy candidate)")

    if r4.get("status") != "ready" or r4.get("dispute_step") != 3:
        reasons.append(f"turn4 status/dispute_step = {r4.get('status')!r}/{r4.get('dispute_step')!r}, expected ready/3")
    dc = r4.get("dispute_context") or {}
    fresh_txn = dc.get("selected_transaction") or {}
    if fresh_txn.get("amount") != 1053.25:
        reasons.append(
            f"turn4 dispute_context.selected_transaction amount={fresh_txn.get('amount')!r}, "
            f"expected 1053.25 — Step-3 confirmation used a STALE selection, not the fresh ordinal pick"
        )
    return (len(reasons) == 0), reasons, {"turn4_dispute_context": dc}


# ---------------------------------------------------------------------------
# Case 3 — Bug B regression: genuine zero-match must not silently substitute
# ---------------------------------------------------------------------------

def check_bug_b_regression_clean_no_match():
    state = {}
    _turn("I don't recognize a charge", state)
    _turn("swiggy", state)
    original_candidates = list(state.get("last_transaction_results", []))
    r3 = _turn("no jan 2020", state)  # zero real Swiggy transactions in this month (DB starts mid-2025)

    reasons = []
    if r3.get("status") != "clarify":
        reasons.append(f"turn3 status={r3.get('status')!r}, expected clarify")
    msg3 = r3.get("message", "") or ""
    if not msg3.startswith("I couldn't find a match"):
        reasons.append(f"turn3 message did not cleanly report no-match: {msg3[:120]!r}")
    after_candidates = state.get("last_transaction_results", [])
    if after_candidates != original_candidates:
        reasons.append(
            "turn3 silently swapped last_transaction_results instead of re-showing the "
            f"original 2 candidates: now {after_candidates}"
        )
    if state.get("selected_transaction") is not None:
        reasons.append(f"turn3 silently auto-selected a transaction: {state.get('selected_transaction')}")
    return (len(reasons) == 0), reasons, {"turn3_message": msg3[:120]}


# ---------------------------------------------------------------------------
# Case 4 — Clean single-match case: no unnecessary disambiguation
# ---------------------------------------------------------------------------

def check_clean_single_match_no_disambiguation():
    state = {}
    _turn("I don't recognize a charge", state)
    r2 = _turn("croma", state)  # appears exactly once in the turn-1 recent-30-days list

    reasons = []
    if r2.get("status") != "ready":
        reasons.append(f"status={r2.get('status')!r}, expected ready (single unambiguous match, no narrowing needed)")
    sel = r2.get("selected_transaction") or {}
    if "croma" not in (sel.get("merchant") or "").lower():
        reasons.append(f"selected_transaction merchant={sel.get('merchant')!r}, expected a Croma match")
    if state.get("candidate_transactions"):
        reasons.append(f"unexpected leftover candidate_transactions: {state.get('candidate_transactions')}")
    return (len(reasons) == 0), reasons, {"turn2_status": r2.get("status"), "selected": sel}


# ---------------------------------------------------------------------------
# Case 5 — Decline/inquire spot checks (unrelated flows untouched)
# ---------------------------------------------------------------------------

def check_decline_inquire_spot_checks():
    reasons = []
    cases = [
        ("show my declines", "decline"),
        ("why was my flipkart payment declined", "decline"),
        ("show my transactions above 3000", "inquire"),
        ("show my transactions this month", "inquire"),
    ]
    observed = []
    for q, expected_intent in cases:
        state = {}
        try:
            r = _turn(q, state)
        except Exception as e:  # pragma: no cover - failure path
            reasons.append(f"{q!r} raised {e.__class__.__name__}: {e}")
            continue
        status = r.get("status")
        intent = r.get("detected_intent")
        observed.append((q, status, intent))
        if status not in ("ready", "clarify"):
            reasons.append(f"{q!r} -> unexpected status {status!r}")
        if status == "ready" and intent != expected_intent:
            reasons.append(f"{q!r} -> detected_intent {intent!r}, expected {expected_intent!r}")
    return (len(reasons) == 0), reasons, {"observed": observed}


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

CHECKS = [
    ("bug8_ambiguity_then_month_fallback", check_bug8_ambiguity_then_month_fallback),
    ("bug_a_regression_fresh_selection", check_bug_a_regression_fresh_selection),
    ("bug_b_regression_clean_no_match", check_bug_b_regression_clean_no_match),
    ("clean_single_match_no_disambiguation", check_clean_single_match_no_disambiguation),
    ("decline_inquire_spot_checks", check_decline_inquire_spot_checks),
]


def run_all(verbose=True):
    results = []
    for name, fn in CHECKS:
        ok, reasons, detail = fn()
        results.append((name, ok, reasons, detail))
        if verbose:
            print(f"{'PASS' if ok else 'FAIL'}  {name}")
            for r in reasons:
                print(f"      - {r}")
    passed = sum(1 for _, ok, _, _ in results if ok)
    total = len(results)
    if verbose:
        print(f"\n=== {passed}/{total} passed ===")
    return passed, total, results


def test_dispute_flow_all_green():
    from rag.warmup import warm_indexes
    warm_indexes()
    passed, total, results = run_all(verbose=False)
    detail = "; ".join(f"{name}: {reasons}" for name, ok, reasons, _ in results if not ok)
    assert passed == total, f"{total - passed} dispute-flow cases failing ({passed}/{total}): {detail}"


if __name__ == "__main__":
    from rag.warmup import warm_indexes
    warm_indexes()
    run_all(verbose=True)
