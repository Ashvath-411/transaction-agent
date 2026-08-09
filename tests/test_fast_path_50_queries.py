"""
50-query regression: every case must resolve on the fast path (no Gemini deferral).

Run:  python -m pytest tests/test_fast_path_50_queries.py -q
  or: python -m tests.test_fast_path_50_queries
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from extractors.fast_param_extractor import run_layered_extraction_traced

# (label, intent, query) — all 50 must get decision == "fast"
FAST_PATH_CASES: list[tuple[str, str, str]] = [
    # ── dispute: intent noise + typos (the original bug class) ───────────
    ("dispute-typo", "dispute", "i wabnt dispute amazon india transaction on 22 may 2026"),
    ("dispute-typo", "dispute", "i want to dispute amazon india on 22 may 2026"),
    ("dispute-typo", "dispute", "raise dispute for amazon india on 22 may 2026"),
    ("dispute-typo", "dispute", "dispute amazon india charge on 22 may 2026"),
    ("dispute-typo", "dispute", "i want chargeback for amazon india on 22 may 2026"),
    ("dispute-typo", "dispute", "fraudulent amazon india transaction on 22 may 2026"),
    ("dispute-typo", "dispute", "i wabnt dispute flipkard on 15 june 2026"),
    # ── dispute: cold-start (no merchant in query — empty filters is fine) ─
    ("dispute-cold", "dispute", "i don't recognize this transaction"),
    ("dispute-cold", "dispute", "there's a charge i didn't make"),
    ("dispute-cold", "dispute", "i want to dispute this charge"),
    ("dispute-cold", "dispute", "this looks fraudulent"),
    # ── inquire: pure categorical ────────────────────────────────────────
    ("inquire-cat", "inquire", "show my dining transactions"),
    ("inquire-cat", "inquire", "grocery spends"),
    ("inquire-cat", "inquire", "fuel transactions"),
    ("inquire-cat", "inquire", "show my amazon transactions"),
    ("inquire-cat", "inquire", "netflix payments"),
    ("inquire-cat", "inquire", "swiggy instamart orders"),
    # ── inquire: typos ───────────────────────────────────────────────────
    ("inquire-typo", "inquire", "flipkard purchases"),
    ("inquire-typo", "inquire", "swigy orders"),
    ("inquire-typo", "inquire", "transactions at zomatto"),
    ("inquire-typo", "inquire", "rapidio rides"),
    # ── inquire: dates / amounts ─────────────────────────────────────────
    ("inquire-date", "inquire", "transactions last 15 days"),
    ("inquire-date", "inquire", "show my transactions this month"),
    ("inquire-date", "inquire", "transactions last month"),
    ("inquire-date", "inquire", "transactions on 4 june"),
    ("inquire-date", "inquire", "transactions on 22 may 2026"),
    ("inquire-amt", "inquire", "transactions under 500"),
    ("inquire-amt", "inquire", "spends over 2000"),
    ("inquire-amt", "inquire", "transactions between 1000 and 5000"),
    ("inquire-amt", "inquire", "purchases above rs 2k"),
    # ── inquire: compound ────────────────────────────────────────────────
    ("inquire-compound", "inquire", "amazon transactions last month"),
    ("inquire-compound", "inquire", "dining spends over 1000 last 30 days"),
    ("inquire-compound", "inquire", "swiggy orders under 500"),
    ("inquire-compound", "inquire", "food and travel transactions"),
    ("inquire-compound", "inquire", "my debit transactions over 5000"),
    ("inquire-compound", "inquire", "zomato orders this month"),
    # ── inquire: open-ended (empty filters, still fast) ──────────────────
    ("inquire-open", "inquire", "show my transactions"),
    ("inquire-open", "inquire", "show my recent activity"),
    # ── decline: listing ─────────────────────────────────────────────────
    ("decline-list", "decline", "show my declined transactions"),
    ("decline-list", "decline", "declines last 15 days"),
    ("decline-list", "decline", "authorization declines"),
    ("decline-list", "decline", "declined transactions this month"),
    # ── decline: stage-specific ──────────────────────────────────────────
    ("decline-stage", "decline", "otp failed declines"),
    ("decline-stage", "decline", "insufficient credit declines"),
    ("decline-stage", "decline", "authentication declines last month"),
    ("decline-stage", "decline", "why was my swiggy payment declined"),
    # ── dispute: merchant-only selection phrasing ────────────────────────
    ("dispute-select", "dispute", "the amazon one"),
    ("dispute-select", "dispute", "dispute the swiggy charge"),
    ("dispute-select", "dispute", "dispute flipkard on 4 june"),
    ("dispute-typo", "dispute", "dispute swiggy payment on 4 june"),
]


def test_all_50_queries_use_fast_path():
    failures = []
    for label, intent, query in FAST_PATH_CASES:
        _filters, trace = run_layered_extraction_traced(query, intent)
        if trace["decision"] != "fast":
            failures.append(
                f"[{label}] {query!r} -> {trace['decision']}: {trace['reason']}"
            )
    assert len(FAST_PATH_CASES) == 50, f"expected 50 cases, got {len(FAST_PATH_CASES)}"
    assert not failures, "Gemini deferral on fast-path cases:\n" + "\n".join(failures)


def main() -> None:
    passed = 0
    failed = []
    for label, intent, query in FAST_PATH_CASES:
        _filters, trace = run_layered_extraction_traced(query, intent)
        ok = trace["decision"] == "fast"
        status = "PASS" if ok else "FAIL"
        print(f"{status} [{label:16}] {query!r}")
        if not ok:
            print(f"       reason: {trace['reason']}")
            failed.append(query)
        else:
            passed += 1
    print("=" * 80)
    print(f"{passed}/{len(FAST_PATH_CASES)} fast-path | {len(failed)} deferred to Gemini")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
