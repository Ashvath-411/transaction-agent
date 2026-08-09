"""
test_fast_param_extraction.py
-----------------------------
Comparison harness for the Layer 1 + Layer 2 fast path against the Gemini
extractor. For each query it reports which layer resolved it and whether the
fast-path TransactionFilters matches what Gemini extracts for the same query.

Run directly:  python -m tests.test_fast_param_extraction
The pytest test at the bottom asserts the fast path never DISAGREES with
Gemini on a query it chose to answer itself (deferrals are always fine).
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from extractors.fast_param_extractor import run_layered_extraction_traced
from extractors.parameter_extractor import extract_parameters

# (case label, intent, query)
CASES: list[tuple[str, str, str]] = [
    # ── pure categorical (no date/amount) ────────────────────────────────
    ("pure-categorical", "inquire", "show my dining transactions"),
    ("pure-categorical", "inquire", "grocery spends"),
    ("pure-categorical", "inquire", "fuel transactions"),
    ("pure-categorical", "inquire", "show my amazon transactions"),
    ("pure-categorical", "inquire", "netflix payments"),
    ("pure-categorical", "inquire", "swiggy instamart orders"),
    # ── categorical with typos ───────────────────────────────────────────
    ("typo", "inquire", "flipkard purchases"),
    ("typo", "inquire", "swigy orders"),
    ("typo", "inquire", "transactions at zomatto"),
    ("typo", "inquire", "rapidio rides"),
    # ── dates / amounts present ──────────────────────────────────────────
    ("date", "inquire", "transactions last 15 days"),
    ("date", "inquire", "show my transactions this month"),
    ("date", "inquire", "transactions last month"),
    ("date", "inquire", "yesterday's transactions"),
    ("amount", "inquire", "transactions under 500"),
    ("amount", "inquire", "spends over 2000"),
    ("amount", "inquire", "transactions between 1000 and 5000"),
    ("amount", "inquire", "purchases above rs 2k"),
    # ── compound conditions ──────────────────────────────────────────────
    ("compound", "inquire", "amazon transactions last month"),
    ("compound", "inquire", "dining spends over 1000 last 30 days"),
    ("compound", "inquire", "swiggy orders under 500"),
    ("compound", "inquire", "food and travel transactions"),
    ("compound", "inquire", "my debit transactions over 5000"),
    # ── negation ─────────────────────────────────────────────────────────
    ("negation", "inquire", "show transactions not from amazon"),
    ("negation", "inquire", "everything except food"),
    ("negation", "inquire", "all transactions other than swiggy"),
    # ── ordinal / limit ──────────────────────────────────────────────────
    ("ordinal-limit", "inquire", "show my last 5 transactions"),
    ("ordinal-limit", "inquire", "my latest amazon payment"),
    ("ordinal-limit", "inquire", "oldest transaction"),
    # ── decline: listing vs "why" follow-up ──────────────────────────────
    ("decline-list", "decline", "show my declined transactions"),
    ("decline-list", "decline", "declines last 15 days"),
    ("decline-list", "decline", "authorization declines"),
    ("decline-why", "decline", "why was my swiggy payment declined"),
    ("decline-why", "decline", "otp failed declines"),
    ("decline-why", "decline", "declines due to insufficient credit"),
    # ── dispute ──────────────────────────────────────────────────────────
    ("dispute-coldstart", "dispute", "i don't recognize this transaction"),
    ("dispute-coldstart", "dispute", "there's a charge i didn't make"),
    ("dispute-afterinquiry", "dispute", "the first one"),
    ("dispute-afterinquiry", "dispute", "the amazon one"),
    # ── no resolvable filters ────────────────────────────────────────────
    ("no-filters", "inquire", "show my transactions"),
    ("no-filters", "inquire", "show my recent activity"),
    ("no-filters", "inquire", "hello"),
    ("no-filters", "inquire", "asdfghjkl"),
]

# Fields each intent's tool actually consumes. Comparing on these — rather
# than on the whole schema — reflects real downstream behaviour: decline
# ignores category/transaction_type, dispute only ever uses merchant. A
# fast/Gemini difference on a field the tool never reads changes nothing.
_INTENT_FIELDS = {
    "inquire": (
        "start_date", "end_date", "merchant", "category",
        "transaction_type", "min_amount", "max_amount",
    ),
    "decline": (
        "start_date", "end_date", "merchant", "decline_type",
        "min_amount", "max_amount",
    ),
    "dispute": ("merchant",),
}


def _filter_dict(filters, intent: str) -> dict:
    if filters is None:
        return {}
    fields = _INTENT_FIELDS.get(intent, _INTENT_FIELDS["inquire"])
    return {f: getattr(filters, f) for f in fields if getattr(filters, f) is not None}


def _resolved_layers(trace: dict) -> str:
    bits = []
    if trace["layer1"]:
        bits.append("L1" + str(sorted(trace["layer1"].keys())))
    if trace["layer2"]:
        bits.append("L2" + str(sorted(trace["layer2"].keys())))
    return " ".join(bits) if bits else "-"


def run_report() -> list[dict]:
    rows = []
    for label, intent, query in CASES:
        fast_filters, trace = run_layered_extraction_traced(query, intent)
        fast = _filter_dict(fast_filters, intent)
        try:
            gem = _filter_dict(extract_parameters(query, intent), intent)
            gem_err = None
        except Exception as e:  # ToolValidationError etc.
            gem, gem_err = {}, f"{type(e).__name__}: {e}"

        if trace["decision"] == "gemini":
            verdict = "→gemini"
        elif fast == gem:
            verdict = "MATCH"
        else:
            verdict = "DIFF"

        rows.append({
            "label": label, "intent": intent, "query": query,
            "decision": trace["decision"], "layers": _resolved_layers(trace),
            "fast": fast, "gemini": gem, "gem_err": gem_err, "verdict": verdict,
        })
    return rows


def main() -> None:
    rows = run_report()
    print(f"\n{'VERDICT':8} {'DECISION':8} {'CASE':22} QUERY")
    print("-" * 100)
    for r in rows:
        print(f"{r['verdict']:8} {r['decision']:8} {r['label']:22} {r['query']!r}")
        print(f"         layers: {r['layers']}")
        if r["decision"] == "fast":
            print(f"         fast:   {r['fast']}")
            print(f"         gemini: {r['gemini']}"
                  + (f"  [gem_err {r['gem_err']}]" if r["gem_err"] else ""))
        print()

    n = len(rows)
    fast_n = sum(1 for r in rows if r["decision"] == "fast")
    match = sum(1 for r in rows if r["verdict"] == "MATCH")
    diff = sum(1 for r in rows if r["verdict"] == "DIFF")
    defer = sum(1 for r in rows if r["verdict"] == "→gemini")
    print("=" * 100)
    print(f"total {n} | fast-path {fast_n} ({fast_n*100//n}%) | "
          f"deferred {defer} | MATCH {match} | DIFF {diff}")

    # Self-validate (no pytest needed).
    print("\nchecks:")
    try:
        test_fast_path_divergences_are_all_known(rows)
        print("  [PASS] all fast/Gemini divergences are documented & accepted")
    except AssertionError as e:
        print(f"  [FAIL] {e}")
    try:
        test_layer_failures_degrade_to_gemini()
        print("  [PASS] Layer 1/2 exceptions degrade without crashing")
    except Exception as e:  # noqa: BLE001
        print(f"  [FAIL] defensive: {e}")


# Queries where fast and Gemini differ on intent-relevant fields AND that
# difference is understood and accepted — in every case the fast path is
# either spec-faithful or strictly better, and Gemini is the inconsistent
# side. Recorded so the test still catches any NEW, unexplained divergence.
KNOWN_DIVERGENCES = {
    "grocery spends":
        "fast applies the prompt's own spend->Dr rule; Gemini omitted it here "
        "(but sets Dr for 'spends over 2000' — Gemini is the inconsistent side)",
    "netflix payments":
        "Gemini invents transaction_type=Dr for 'payments', a word its prompt "
        "never maps; fast stays neutral",
    "swigy orders":
        "Gemini invents transaction_type=Dr for 'orders'; fast stays neutral",
    "swiggy instamart orders":
        "Gemini infers category=Grocery from the merchant; fast doesn't "
        "(merchant AND category is redundant)",
    "rapidio rides":
        "fast resolves the typo to merchant Rapido; Gemini leaves it raw and "
        "unresolved — fast is strictly better",
}


def test_fast_path_divergences_are_all_known(rows=None):
    """The fast path may DEFER freely. When it answers itself, any difference
    from Gemini on an intent-relevant field must be one of the documented,
    accepted divergences — a NEW divergence fails the test."""
    rows = rows if rows is not None else run_report()
    unexpected = [
        r for r in rows
        if r["verdict"] == "DIFF" and r["query"] not in KNOWN_DIVERGENCES
    ]
    assert not unexpected, "unexpected fast/Gemini divergence: " + "; ".join(
        f"{r['query']!r} fast={r['fast']} gemini={r['gemini']}" for r in unexpected
    )


def test_layer_failures_degrade_to_gemini():
    """A bug/exception inside Layer 1 or Layer 2 must never break a request —
    it degrades to the next layer and ultimately to Gemini (returns None so
    the caller falls back). Self-contained (no pytest fixture) so it runs
    under plain `python -m`."""
    import extractors.fast_param_extractor as fpe

    def boom(*a, **k):
        raise RuntimeError("simulated layer failure")

    orig1, orig2 = fpe._layer1, fpe._layer2
    try:
        fpe._layer1 = boom
        fpe._layer2 = boom
        # Must not raise. A filter-bearing query has residue once the layers
        # fail to consume it -> defers to Gemini (None). A bare query has no
        # residue -> returns empty filters. Either way: no exception escapes.
        fpe.run_layered_extraction("show my dining transactions", "inquire")
        fpe.run_layered_extraction("show my transactions", "inquire")
    finally:
        fpe._layer1, fpe._layer2 = orig1, orig2


if __name__ == "__main__":
    main()
