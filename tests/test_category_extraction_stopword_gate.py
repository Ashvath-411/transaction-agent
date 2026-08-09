"""
Regression test for the Pass-2 (semantic category) stopword-gate fix
(overnight hardening pass, Task 3 follow-up — root cause underneath
disp-followup-006/007/009/014's "inquire turn produced no
last_transaction_results to narrow from" failures).

Root cause: extractors/fast_param_extractor.py's Pass 1 (merchant)
already skips single-word grams in _MERCHANT_STOPWORDS/_FILLER before
checking their embedding -- Pass 2 (category/decline_type) had no such
guard at all, so a Hinglish generic-spend word ("kharcha" = "expense") got
checked directly, and its bge-small embedding happens to sit close to
"recharge" (cosine ~0.65, a cross-lingual embedding artifact, not a real
utilities signal). "dikhao mera uber ka kharcha" ("show my uber spending")
picked up a spurious category="Utilities, Rent & Insurance" filter
alongside the correct merchant="Uber" -- since Uber transactions aren't
categorized as Utilities, the AND of both filters returned zero real rows
even though the customer has real Uber transactions.

Fix: (1) added "kharcha"/"kharch"/"paisa"/"paise" to _FILLER, the same
place "spends" (their English equivalent) already lives; (2) Pass 2 now
skips any single-word gram already in _MERCHANT_STOPWORDS/_FILLER before
its embedding is even checked, mirroring Pass 1's existing guard.

Run: pytest tests/test_category_extraction_stopword_gate.py -q
"""
from __future__ import annotations

from nodes.parameter_node import parameter_node


def test_kharcha_no_longer_adds_spurious_utilities_category():
    f = parameter_node(query="dikhao mera uber ka kharcha", intent="inquire", trace=None)
    assert f.merchant == "Uber"
    assert not f.category


def test_kharcha_with_swiggy_no_spurious_category():
    f = parameter_node(query="kharcha kitna hua swiggy pe", intent="inquire", trace=None)
    assert f.merchant == "Swiggy"
    assert not f.category


def test_genuine_utilities_category_queries_still_resolve():
    """Sanity guard: the stopword gate must not suppress real category
    signals -- only single-word grams already in the filler/stopword sets
    are skipped, and none of these words are in either set."""
    f1 = parameter_node(query="my mobile recharge bills", intent="inquire", trace=None)
    assert f1.category == ["Utilities, Rent & Insurance"]

    f2 = parameter_node(query="show my utilities spending", intent="inquire", trace=None)
    assert f2.category == ["Utilities, Rent & Insurance"]
