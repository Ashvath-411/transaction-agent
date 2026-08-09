"""
State-machine transition regression test (Task 1).

Concrete bug (found live via trace_app.py / manual multi-turn testing):

    "show recent declines"        -> browse list of recent declines
    "why did the last one decline" -> correctly narrows to the LAST decline
                                       in that list (detail mode)
    "first one?"                   -> BUG: pending_intent/awaiting_selection
                                       were cleared the instant decline
                                       detail mode was entered, so this bare
                                       ordinal follow-up fell through to a
                                       FRESH intent reclassification instead
                                       of staying in the decline flow. On the
                                       real RAG classifier this reclassifies
                                       "first one?" as dispute intent,
                                       hijacking the flow.

Root cause: agents/pipeline.py only re-armed the decline "awaiting
selection" window on LIST turns (`not decline_detail_mode`), not on DETAIL
turns -- even though the underlying candidate list (last_transaction_results)
is still fully intact and still a valid thing to keep narrowing against.
State should win over a fresh (unreliable, 2-token) intent reclassification
whenever the conversation is still meaningfully mid-flow.

This is a DETERMINISTIC test (drives agents.pipeline.run_pre_pipeline
directly, plus the real deterministic decline_summary_tool to prime
last_transaction_results the same way the live model's tool call would) --
same harness pattern as tests/test_decline_flow_eval.py's `_prime_tool`.
The RAG intent classifier IS exercised live (not mocked) because the bug is
specifically about whether pipeline STATE overrides an unreliable fresh
classification -- mocking it out would hide exactly the regression this
test exists to catch.

Run:  pytest tests/test_state_machine_transitions.py -q
"""
from __future__ import annotations

import pytest


class _Actions:
    skip_summarization = False


class _Ctx:
    """Minimal ToolContext stand-in with a plain-dict state (get/set/contains)."""

    def __init__(self, state: dict):
        self.state = state
        self.actions = _Actions()


def _turn(query: str, state: dict) -> dict:
    from agents.pipeline import run_pre_pipeline
    return run_pre_pipeline(query=query, tool_context=_Ctx(state))


def _prime_decline_list(state: dict) -> None:
    """Simulate the model's tool call after a decline LIST turn -- the
    deterministic decline_summary_tool, not a model call. Mirrors
    tests/test_decline_flow_eval.py::_prime_tool."""
    from tools.decline_summary_tool import decline_summary_tool
    decline_summary_tool(
        decline_type=state.get("decline_type_lock"),
        limit=state.get("decline_limit_lock"),
        tool_context=_Ctx(state),
    )


@pytest.fixture(scope="module", autouse=True)
def _warm():
    from rag.warmup import warm_indexes
    warm_indexes()


def test_decline_detail_then_bare_ordinal_stays_in_decline_flow():
    state: dict = {}

    r1 = _turn("show recent declines", state)
    assert r1["status"] == "ready"
    assert r1["detected_intent"] == "decline"
    assert state.get("decline_detail_mode") is False

    _prime_decline_list(state)
    original_list = list(state.get("last_transaction_results", []))
    assert len(original_list) >= 2, "fixture DB must have 2+ recent declines for this test to be meaningful"

    r2 = _turn("why did the last one decline", state)
    assert r2["status"] == "ready"
    assert r2["detected_intent"] == "decline"
    assert state.get("decline_detail_mode") is True
    assert state.get("selected_transaction") == original_list[-1]

    # The bug: this bare ordinal follow-up used to leak out of the decline
    # flow entirely (pending_intent/awaiting_selection had already been
    # cleared by the detail turn above) and get reclassified as a fresh,
    # unrelated intent (observed live: "dispute").
    r3 = _turn("first one?", state)
    assert r3["status"] == "ready", (
        f"expected the decline flow to stay armed and resolve 'first one?' "
        f"against the still-loaded decline list; got status={r3['status']!r} "
        f"message={r3.get('message')!r}"
    )
    assert r3["detected_intent"] == "decline", (
        f"'first one?' should resolve within the still-active decline flow, "
        f"not be reclassified as {r3['detected_intent']!r} -- this is the "
        f"state-leak regression"
    )
    assert state.get("decline_detail_mode") is True
    assert state.get("selected_transaction") == original_list[0], (
        "'first one?' must resolve against the ORIGINAL decline list from "
        "turn 1, not be lost when turn 2 narrowed to a single record"
    )


def test_dispute_confirmation_still_wins_over_reclassification():
    """Sanity guard: the AWAITING_DISPUTE_CONFIRMATION state must still take
    priority over a fresh classification for a short answer, unaffected by
    the decline-flow fix above (different state, same 'state wins' rule)."""
    state: dict = {}
    _turn("I don't recognize a charge on my card", state)
    _turn("swiggy", state)
    r3 = _turn("the second one", state)
    assert r3["status"] == "ready", f"expected dispute to resolve, got {r3}"
    assert state.get("awaiting_dispute_confirmation") is True

    r4 = _turn("yes", state)
    assert r4["status"] == "ready"
    assert r4.get("dispute_step") == 3


def test_genuine_topic_switch_still_releases_decline_flow():
    """Sanity guard: the fix must not make the decline flow permanently
    sticky -- an unambiguous topic switch (long query with topic-signal
    words) still releases it, same as before this fix."""
    state: dict = {}
    r1 = _turn("show recent declines", state)
    assert r1["status"] == "ready"
    _prime_decline_list(state)

    r2 = _turn("why did the last one decline", state)
    assert r2["status"] == "ready"
    assert state.get("decline_detail_mode") is True

    r3 = _turn("show me my dining transactions this month", state)
    assert r3["status"] == "ready"
    assert r3["detected_intent"] == "inquire", (
        "an unambiguous topic switch must still release the decline flow"
    )


if __name__ == "__main__":
    import sys
    from rag.warmup import warm_indexes
    warm_indexes()

    failures = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS  {name}")
            except AssertionError as e:
                failures += 1
                print(f"FAIL  {name}: {e}")
    print(f"\n=== {'ALL PASSED' if failures == 0 else f'{failures} FAILED'} ===")
    sys.exit(1 if failures else 0)
