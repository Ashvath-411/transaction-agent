"""
Multi-clause amount-validation regression test (Task 3).

Bug: tools.enrich_transactions._build_clause_group / build_query already
scoped each clause's own min_amount/max_amount correctly at the SQL level
(confirmed live, no cross-clause bleed in the WHERE clause itself) -- but
enrich_transactions() only ever ran validate_inputs() against the FLAT
min_amount/max_amount args, which are None whenever `clauses` is used
instead. A clause's own min/max bounds reached build_query completely
unvalidated: a negative bound, or an inverted range (min > max) inside one
clause, silently produced a query matching zero (or, for a negative bound,
effectively unbounded/wrong) rows instead of the same clean
ToolValidationError the identical bad values get in the flat (non-clause)
path. A customer asking a multi-merchant question with one badly-parsed
clause would just see "no matching transactions" with no indication their
range was invalid, while an operator/QA report classifies this as an
"amount validation" gap specific to the multi-clause path.

Fix: tools/enrich_transactions.py extracts the negative/inverted-range
checks into _validate_amount_bounds(), called both by validate_inputs()
(flat path, unchanged) and once per clause in enrich_transactions() itself
before build_query ever runs.

Run:  pytest tests/test_enrich_transactions_clauses.py -q
"""
from __future__ import annotations

from tools.enrich_transactions import enrich_transactions


def _valid_multi_clause_bounds() -> list[dict]:
    """3 clauses, 3 different merchants, each with its OWN distinct and
    non-overlapping amount band, chosen from real data ranges so this is a
    genuine end-to-end DB check, not just a unit test of the SQL string."""
    return [
        {"merchant": "Swiggy", "min_amount": 500, "max_amount": 1000},
        {"merchant": "Amazon India", "min_amount": 10000, "max_amount": 20000},
        {"merchant": "Myntra", "min_amount": 20000, "max_amount": 30000},
    ]


def test_valid_multi_clause_bounds_do_not_bleed_across_clauses():
    out = enrich_transactions(clauses=_valid_multi_clause_bounds(), is_specific_query=True)
    assert out["status"] == "success"
    assert out["total_count"] > 0

    bands = {
        "swiggy": (500, 1000),
        "amazon": (10000, 20000),
        "myntra": (20000, 30000),
    }
    violations = []
    for txn in out["transactions"]:
        desc = (txn.get("transaction_description") or "").lower()
        amount = txn["amount"]
        for key, (lo, hi) in bands.items():
            if key in desc and not (lo <= amount <= hi):
                violations.append((desc, amount, key, lo, hi))
    assert not violations, (
        f"transaction(s) matched under the wrong clause's amount band "
        f"(cross-clause bleed): {violations}"
    )


def test_negative_min_amount_in_a_clause_is_rejected():
    clauses = _valid_multi_clause_bounds()
    clauses[1]["min_amount"] = -500  # inject a bad bound into ONE clause
    out = enrich_transactions(clauses=clauses, is_specific_query=True)
    assert out["status"] == "validation_error"
    assert out["code"] == "INVALID_MIN_AMOUNT"


def test_negative_max_amount_in_a_clause_is_rejected():
    clauses = _valid_multi_clause_bounds()
    clauses[2]["max_amount"] = -1
    out = enrich_transactions(clauses=clauses, is_specific_query=True)
    assert out["status"] == "validation_error"
    assert out["code"] == "INVALID_MAX_AMOUNT"


def test_inverted_range_in_a_clause_is_rejected():
    clauses = _valid_multi_clause_bounds()
    clauses[0]["min_amount"], clauses[0]["max_amount"] = 1000, 500  # inverted
    out = enrich_transactions(clauses=clauses, is_specific_query=True)
    assert out["status"] == "validation_error"
    assert out["code"] == "INVALID_AMOUNT_RANGE"


def test_flat_path_amount_validation_unaffected():
    """Sanity guard: the fix must not change the pre-existing flat
    (non-clause) validation behavior."""
    out = enrich_transactions(merchant="Swiggy", min_amount=1000, max_amount=500,
                               is_specific_query=True)
    assert out["status"] == "validation_error"
    assert out["code"] == "INVALID_AMOUNT_RANGE"
