"""
Regression test for the dispute-fallback display-cap fix (overnight
hardening pass, Task 3 — tests/fixtures/dispute_narrowing_corpus.json
disp-cold-002).

Bug: when transaction_selector's amount step (±10%/±50 band) doesn't
narrow the _dispute_db_fallback's merchant-only result set (up to its own
limit=50) down to one record, agents/pipeline.py dumped EVERY fetched
record into one numbered list -- "I found 50 matching transactions"
followed by 50 lines. Not an amount-tolerance bug (the tolerance band
correctly found zero matches near the stated amount; that's the whole
reason the full merchant list surfaced) -- a presentation bug: an
unusably large pick-list instead of asking for a more specific signal,
same class of issue _decline_narrow_prompt's own DECLINE_NARROW_DISPLAY
cap already solves on the decline side.

Fix: reuse DECLINE_NARROW_DISPLAY as the same cap on this dispute-fallback
message, with a "...and N more" tail and adjusted closing guidance when
truncated. Ordinals still resolve against the FULL last_transaction_results
list regardless of what's displayed (transaction_selector never sees the
truncated `shown` list, only the real one in state).

Fully deterministic (zero live model calls) -- same harness style as
tests/test_dispute_narrowing.py.

Run: pytest tests/test_dispute_fallback_display_cap.py -q
"""
from __future__ import annotations

from agents.pipeline import run_pre_pipeline, DECLINE_NARROW_DISPLAY


class _Ctx:
    def __init__(self, state: dict) -> None:
        self.state = state


def _turn(query: str, state: dict) -> dict:
    return run_pre_pipeline(query=query, tool_context=_Ctx(state))


def test_large_fallback_result_set_is_capped_not_dumped():
    """disp-cold-002's exact turns: a cold-start dispute opener, a
    merchant name matching multiple candidates, then an approximate amount
    that doesn't narrow the (up to 50-record) merchant-only fallback."""
    state: dict = {}
    _turn("there's a charge I never made", state)
    _turn("amazon", state)
    r3 = _turn("the amount was around 1500", state)

    assert r3["status"] == "clarify"
    message = r3["message"]
    # No more than DECLINE_NARROW_DISPLAY numbered rows should be rendered.
    numbered_rows = sum(1 for line in message.splitlines() if line.strip()[:2].rstrip(".").isdigit())
    assert numbered_rows <= DECLINE_NARROW_DISPLAY, (
        f"expected at most {DECLINE_NARROW_DISPLAY} rows, got {numbered_rows}:\n{message}"
    )
    assert "more" in message.lower()


def test_small_candidate_set_not_truncated():
    """Sanity guard: a genuinely small candidate set (the ordinary
    two-Amazon-transaction tie from turn 2 alone) must render every row,
    completely unaffected by the cap."""
    state: dict = {}
    _turn("there's a charge I never made", state)
    r2 = _turn("amazon", state)
    assert r2["status"] == "clarify"
    assert "more" not in r2["message"].lower()
    assert "AMAZON" in r2["message"].upper()
