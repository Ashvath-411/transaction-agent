"""
Regression test for the merchant_resolver short-token false-positive fix
(overnight hardening pass, Task 3, root cause underlying most of 2d's
"Cluster A" selection failures).

Root cause: resolve_merchant()'s substring step (bidirectional containment)
and fuzzy step (difflib ratio >= 0.72) had no minimum length guard on the
QUERY token. Very short, common English/Hindi conversational words
coincidentally overlap enough with a real merchant name or alias to cross
the old bar:
  - "jo" (Hinglish, from "jo maine kiya" = "which I did") -> "Jio"
    (fuzzy ratio 0.80)
  - "don" (from "don't") -> "McDonald's" (literal substring of "mcdonalds")
  - "doing" -> "Domino's" (fuzzy ratio 0.727 against the "domino" alias key)

This corrupted dispute-flow turn 0 in tests/fixtures/dispute_narrowing_
corpus.json's disp-cold-005/disp-cold-014: the pipeline believed a merchant
had already been named on a purely conversational opener and jumped
straight to a (wrong) narrowed state, skipping the intended "ask the
customer which merchant" cold-start flow entirely.

Fix (extractors/merchant_resolver.py):
  - FUZZY_THRESHOLD raised 0.72 -> 0.85. Every corpus-verified genuine typo
    target (swigy->Swiggy, zomat->Zomato, flpkart->Flipkart, amazn->amazon)
    scores >=0.909; every observed false positive scored <=0.80. 0.85 sits
    cleanly in that gap.
  - MIN_TOKEN_LEN_FOR_FUZZY_MATCH=4 gates both the "query contained in a
    known merchant name" substring direction and the fuzzy step entirely.
    The reverse substring direction ("known merchant name contained in the
    query") is NOT gated -- its safety comes from the merchant name's own
    length, not the query's, so multi-word queries containing a full
    merchant name are unaffected.

Run: pytest tests/test_merchant_resolver_short_tokens.py -q
"""
from __future__ import annotations

import pytest

from extractors.merchant_resolver import resolve_merchant


@pytest.mark.parametrize("word", ["jo", "don", "doing", "fishy"])
def test_short_conversational_words_no_longer_spuriously_resolve(word):
    """These are real false positives observed live in dispute cold-start
    openers -- none of them should resolve to a merchant at all."""
    assert resolve_merchant(word) == word


@pytest.mark.parametrize("word,expected", [
    ("amazn", "Amazon India"),
    ("swigy", "Swiggy"),
    ("flpkart", "Flipkart"),
    ("zomat", "Zomato"),
    ("rapidio", "Rapido"),
])
def test_genuine_typos_still_resolve(word, expected):
    """The raised threshold must not break real corpus-verified typo
    correction (tests/fixtures/param_extraction_corpus.json ext-043/044/045/046)."""
    assert resolve_merchant(word) == expected


@pytest.mark.parametrize("word,expected", [
    ("mcd", "McDonald's"),
    ("jio", "Jio"),
    ("kfc", "KFC"),
    ("lic", "LIC"),
    ("amazon", "Amazon India"),
])
def test_exact_and_alias_matches_unaffected_by_length_guard(word, expected):
    """Exact matches and the alias table (steps 1-2) run before the length
    guard and must be completely unaffected by it, including short real
    merchant names typed exactly."""
    assert resolve_merchant(word) == expected


def test_multiword_query_containing_full_merchant_name_unaffected():
    """The 'known merchant name contained in the query' substring direction
    is deliberately NOT length-gated -- a full merchant name embedded in a
    longer query must still resolve regardless of how that changes the
    query token's own length."""
    assert resolve_merchant("air india flight ticket") == "Air India"
    assert resolve_merchant("tata cliq order") == "Tata CLiQ"


def test_reliance_apollo_air_still_deliberately_ambiguous():
    """Sanity guard: the pre-existing deliberate-ambiguity markers (two
    merchants share a bare word) are untouched by this fix."""
    assert resolve_merchant("reliance") == "reliance"
    assert resolve_merchant("apollo") == "apollo"
    assert resolve_merchant("air") == "air"
