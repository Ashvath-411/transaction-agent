"""
Regression test for the merchant-scoped-ordinal fix (overnight hardening
pass, Task 3, Cluster B — tests/fixtures/dispute_narrowing_corpus.json
disp-followup-011).

Bug: transaction_selector resolved ordinals ("the second charge") against
the WHOLE currently-loaded list positionally, ignoring any merchant name
also present in the same query. "show my zepto and blinkit spends" ->
"the zepto one, the second charge, wasn't me" picked the list's 2nd record
overall (a Blinkit transaction) instead of the 2nd ZEPTO transaction,
because ordinal resolution (steps 2/3) ran before merchant scoping and had
no way to know the customer had already narrowed by merchant in the same
sentence.

Fix (nodes/transaction_selector.py): new _scope_to_named_merchant() runs
before the ordinal steps. When the query's merchant signal isolates a
proper non-empty subset of the loaded list, ordinals resolve within that
subset instead of the full list. A bare ordinal with no merchant
qualifier, or a list that's already single-merchant, is completely
unaffected (the scoping helper returns the original list unchanged in
both cases).

Fully deterministic, zero DB/model calls — transaction_selector operates
on synthetic in-memory transaction dicts.

Run: pytest tests/test_transaction_selector_merchant_scoped_ordinal.py -q
"""
from __future__ import annotations

from nodes.transaction_selector import transaction_selector


class _Ctx:
    def __init__(self, state: dict) -> None:
        self.state = state


def _mixed_list() -> list[dict]:
    """Mirrors disp-followup-011's shape: two merchants interleaved by
    date, most-recent first (as enrich_transactions returns them)."""
    return [
        {"transaction_date": "2026-08-01", "transaction_description": "BLINKIT GURGAON", "amount": 500.0},
        {"transaction_date": "2026-07-29", "transaction_description": "BLINKIT GURGAON", "amount": 1302.42},
        {"transaction_date": "2026-07-20", "transaction_description": "ZEPTO MUMBAI", "amount": 800.0},
        {"transaction_date": "2026-07-06", "transaction_description": "ZEPTO MUMBAI", "amount": 3621.0},
        {"transaction_date": "2026-06-30", "transaction_description": "ZEPTO MUMBAI", "amount": 200.0},
    ]


def test_merchant_qualified_ordinal_scopes_to_that_merchant():
    """'the zepto one, the second charge' must pick the 2nd ZEPTO record
    (2026-07-06, 3621.0), not the 2nd record overall (which is Blinkit)."""
    state = {"last_transaction_results": _mixed_list()}
    transaction_selector(query="the zepto one, the second charge, wasn't me", tool_context=_Ctx(state))
    selected = state.get("selected_transaction")
    assert selected is not None
    assert "zepto" in selected["transaction_description"].lower()
    assert selected["amount"] == 3621.0


def test_merchant_qualified_first_scopes_to_that_merchant():
    txns = _mixed_list()
    state = {"last_transaction_results": txns}
    transaction_selector(query="the first blinkit charge", tool_context=_Ctx(state))
    selected = state.get("selected_transaction")
    assert selected is not None
    assert "blinkit" in selected["transaction_description"].lower()
    assert selected["amount"] == 500.0  # most recent Blinkit = index 0 of the Blinkit subset


def test_bare_ordinal_with_no_merchant_still_resolves_against_full_list():
    """Sanity guard: an ordinal with NO merchant qualifier must behave
    exactly as before -- position within the full, unscoped list."""
    txns = _mixed_list()
    state = {"last_transaction_results": txns}
    transaction_selector(query="the second one", tool_context=_Ctx(state))
    selected = state.get("selected_transaction")
    assert selected == txns[1]  # 2nd record overall (a Blinkit txn) -- unchanged behaviour


def test_single_merchant_list_ordinal_unaffected():
    """Sanity guard: when every record already shares the same merchant,
    the scoping helper must be a no-op (matched == full list -> returns
    original), so single-merchant ordinal flows (the common case) are
    completely unaffected by this fix."""
    txns = [t for t in _mixed_list() if "zepto" in t["transaction_description"].lower()]
    state = {"last_transaction_results": txns}
    transaction_selector(query="the second one", tool_context=_Ctx(state))
    selected = state.get("selected_transaction")
    assert selected == txns[1]
