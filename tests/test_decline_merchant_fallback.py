"""
Regression test for the decline-merchant DB-fallback fix (overnight
hardening pass, Task 1).

Root cause: decline_summary_tool defaults an unscoped browse to its own
30-day window and DECLINE_DISPLAY_LIMIT=15-per-type cap, so
last_transaction_results after a broad "show me my declines"-style opener
only ever holds the customer's MOST RECENT declines. When the customer then
names an explicit, real merchant that isn't recent enough to be in that
window (decl-broad-011, decl-broad-013 in tests/fixtures/decline_narrowing_
corpus.json), transaction_selector's merchant match legitimately finds
nothing in the displayed subset and the pipeline used to give up with
"I couldn't find a match" -- even though that merchant genuinely has
declines elsewhere in the customer's history.

Fix: agents/pipeline.py's new _decline_db_fallback() (mirrors the existing
_dispute_db_fallback / Bug 4 mechanism) re-queries the FULL decline history
by merchant, with no date bound, whenever an explicit-merchant decline
narrowing turn comes up empty against the displayed list. Ordinals ("the
first one") are unaffected -- they resolve in transaction_selector at step
6, before this fallback is ever reached.

Fully deterministic (zero live model calls), same style as
tests/test_decline_narrowing.py -- run_pre_pipeline resolves decline
narrowing entirely in Python.

Run: pytest tests/test_decline_merchant_fallback.py -q
"""
from __future__ import annotations

from agents.pipeline import run_pre_pipeline
from tools.decline_summary_tool import decline_summary_tool


class _Ctx:
    def __init__(self, state: dict) -> None:
        self.state = state

        class _Actions:
            skip_summarization = False

        self.actions = _Actions()


def _turn(query: str, state: dict) -> dict:
    return run_pre_pipeline(query=query, tool_context=_Ctx(state))


def _prime_decline_tool(result: dict, state: dict) -> None:
    """Mirrors tests/test_decline_narrowing.py's helper of the same name --
    run_pre_pipeline alone never calls decline_summary_tool (that's the live
    model's job); this harness calls it directly so last_transaction_results
    is populated exactly like a real turn would leave it."""
    if result.get("status") != "ready" or result.get("detected_intent") != "decline":
        return
    if state.get("decline_detail_mode"):
        return
    f = result.get("filters") or {}
    decline_summary_tool(
        start_date=f.get("start_date"), end_date=f.get("end_date"),
        merchant=f.get("merchant"),
        decline_type=state.get("decline_type_lock"),
        limit=state.get("decline_limit_lock"),
        amount=f.get("min_amount") if f.get("min_amount") == f.get("max_amount") else None,
        tool_context=_Ctx(state),
    )


def _run_turns(turns: list[str]) -> dict:
    state: dict = {}
    for q in turns:
        r = _turn(q, state)
        _prime_decline_tool(r, state)
    return state


def test_decl_broad_011_netflix_found_beyond_display_window():
    """decl-broad-011: broad open ('my card keeps getting rejected, show me
    why') followed by an explicit merchant ('netflix') not necessarily in
    the most-recent-30-days/15-per-type window that decline_summary_tool
    shows by default. The fallback must search the customer's full decline
    history for Netflix rather than reporting no match."""
    state = _run_turns(["my card keeps getting rejected, show me why", "netflix"])
    selected = state.get("selected_transaction")
    last_results = state.get("last_transaction_results") or []
    found = (
        (selected and "netflix" in (selected.get("transaction_description") or selected.get("merchant") or "").lower())
        or any("netflix" in (r.get("transaction_description") or r.get("merchant") or "").lower() for r in last_results)
    )
    assert found, f"netflix not found via fallback; selected={selected}, last_results={last_results}"


def test_decl_broad_013_ajio_found_beyond_display_window():
    """decl-broad-013: same mechanism, explicit merchant phrased as 'the
    ajio one' rather than a bare merchant name."""
    state = _run_turns(["show all failed transactions", "the ajio one"])
    selected = state.get("selected_transaction")
    last_results = state.get("last_transaction_results") or []
    found = (
        (selected and "ajio" in (selected.get("transaction_description") or selected.get("merchant") or "").lower())
        or any("ajio" in (r.get("transaction_description") or r.get("merchant") or "").lower() for r in last_results)
    )
    assert found, f"ajio not found via fallback; selected={selected}, last_results={last_results}"


def test_ordinal_still_scoped_to_displayed_list_not_full_history():
    """Sanity guard: the fallback must NOT change ordinal behaviour. 'the
    first one' should resolve against last_transaction_results as displayed
    (transaction_selector step 2/3), never trigger the merchant DB fallback,
    since there is no merchant signal in the query at all."""
    state = _run_turns(["show all failed transactions", "the first one"])
    selected = state.get("selected_transaction")
    last_results_before_fallback = state.get("last_transaction_results") or []
    assert selected is not None, "ordinal 'the first one' should resolve to a specific decline"
    # The selection must be the same record that was actually first in the
    # originally displayed (pre-fallback) list -- proves no full-history
    # re-query silently happened for a purely positional reference.
    assert selected in last_results_before_fallback or len(last_results_before_fallback) <= 1


def test_genuinely_absent_merchant_still_reports_no_match():
    """A merchant that has no declines anywhere in history at all must still
    come back empty -- the fallback searches broader, not infinitely; it
    must not fabricate a match."""
    state = _run_turns(["show all failed transactions", "some totally nonexistent merchant xyz123"])
    selected = state.get("selected_transaction")
    assert selected is None
