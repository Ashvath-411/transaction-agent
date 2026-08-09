"""
merchant_resolver.py
---------------------
Deterministic, no-LLM-call correction of the raw merchant string Gemini
extracts from a customer's query. Runs as a normalization step inside
parameter_extractor.py, AFTER Gemini's extraction and BEFORE the value
reaches any SQL tool.

Why this exists
----------------
Gemini's free-text merchant extraction is generally fine for exact names
("amazon" -> "amazon"), but customers regularly:
  - Misspell a merchant ("rapidio", "flipkard", "swigy")
  - Use a partial/colloquial name that doesn't substring-match the stored
    value cleanly ("mcd" for "McDonald's", "dominos" without the apostrophe)
  - Get autocorrected mid-typing in ways that drift further from the name

The downstream SQL tools do a single `LIKE '%merchant%'` substring match
against `transaction_description` / `merchant`. A typo'd merchant string
either matches nothing (silent zero-result query) or matches the wrong
thing. Rather than asking Gemini to "try harder" (expensive, still
unreliable, and against this project's design principle of keeping LLM use
to extraction/phrasing only), this module does pure deterministic string
matching against the fixed list of merchants that actually exist in the
database (data/merchant_details.csv), exactly the same kind of approach
already used in nodes/transaction_selector.py for transaction references.

Resolution order
-----------------
  1. Exact case-insensitive match against the known merchant list.
  2. Substring match: known merchant name appears in the query token, or
     the query token appears in the known merchant name (handles "amazon"
     matching "Amazon India", "mcdonald" matching "McDonald's").
  3. Fuzzy match via difflib.SequenceMatcher ratio (stdlib, no new
     dependency) against the known list — catches typos like "rapidio" ->
     "Rapido", "flipkard" -> "Flipkart", "swigy" -> "Swiggy". A match is
     only accepted above a similarity threshold (0.72) to avoid false
     positives on short/dissimilar strings.

If nothing clears the threshold, the original (unmodified) string is
returned unchanged — we never invent a merchant, and the SQL LIKE clause
still runs as a fallback in case the stored transaction_description has
wording not present in the merchant_details list (e.g. "AMAZON INDIA
BANGALORE REFUND" contains extra words beyond the canonical merchant name).
"""

from __future__ import annotations

import difflib
import re

# Canonical merchant names exactly as stored in data/merchant_details.csv /
# the seed data. Kept as a static list (not a live DB query) so this stays a
# zero-latency, zero-token in-process lookup on every turn, consistent with
# this project's design goal of minimizing LLM/DB round trips per turn.
KNOWN_MERCHANTS: tuple[str, ...] = (
    "Air India", "Airtel", "Ajio", "Amazon India", "Amazon Pay",
    "Apollo Hospitals", "Apollo Pharmacy", "BPCL", "BYJU'S",
    "Barbeque Nation", "BigBasket", "Blinkit", "BookMyShow", "Coursera",
    "Croma", "DMart", "Decathlon", "Disney+ Hotstar", "Domino's",
    "EaseMyTrip", "Flipkart", "HDFC ERGO", "HPCL", "IndiGo", "IndianOil",
    "Jio", "KFC", "LIC", "MakeMyTrip", "McDonald's", "MedPlus", "Myntra",
    "Namma Yatri", "Netflix", "Nykaa", "Ola", "Paytm", "Practo", "Rapido",
    "Reliance Digital", "Reliance Smart", "Starbucks", "Swiggy",
    "Swiggy Instamart", "Taj Hotels", "Tata CLiQ", "Uber", "Udemy",
    "Unacademy", "Yatra", "Zara", "Zepto", "Zomato",
)

# Common colloquial/abbreviated aliases that don't fuzzy-match well enough
# on their own (too short, or too different in length from the real name).
# Keys are lowercase. Checked before fuzzy matching.
MERCHANT_ALIASES: dict[str, str | None] = {
    "mcd": "McDonald's",
    "mcdonalds": "McDonald's",
    "dominos": "Domino's",
    "domino": "Domino's",
    "byjus": "BYJU'S",
    "byju": "BYJU'S",
    "amazon": "Amazon India",
    "amazon pay": "Amazon Pay",
    "hotstar": "Disney+ Hotstar",
    "disney hotstar": "Disney+ Hotstar",
    "indian oil": "IndianOil",
    "indianoil": "IndianOil",
    "indian oil bills": "IndianOil",
    # "IO" is the common abbreviation for IndianOil at the pump. Bare "io"
    # otherwise fuzzy-matched to "Jio"; pin it (and its typo/keyword forms)
    # explicitly so "IO", "IO oil", "IO bills" resolve to IndianOil.
    "io": "IndianOil",
    "io oil": "IndianOil",
    "io bills": "IndianOil",
    "io bill": "IndianOil",
    "io petrol": "IndianOil",
    "io fuel": "IndianOil",
    "namma": "Namma Yatri",
    "yatri": "Namma Yatri",
    "mmt": "MakeMyTrip",
    "make my trip": "MakeMyTrip",
    "ease my trip": "EaseMyTrip",
    "tata cliq": "Tata CLiQ",
    "hdfc ergo": "HDFC ERGO",
    # These bare words are genuinely ambiguous (two different merchants
    # contain them). Map them to None so the lookup path knows to skip
    # the fuzzy step and return the original string unchanged.
    # "reliance" -> Reliance Digital OR Reliance Smart (two different stores)
    # "apollo"   -> Apollo Hospitals OR Apollo Pharmacy
    # "air"      -> Air India OR Airtel
    # These are handled in the main resolution logic below by checking for
    # None in the alias table.
    "reliance": None,
    "apollo": None,
    "air": None,
    "reliance smart": "Reliance Smart",
    "apollo hospital": "Apollo Hospitals",
    "apollo hospitals": "Apollo Hospitals",
    "apollo pharmacy": "Apollo Pharmacy",
    "apollo medplus": "MedPlus",
}

# Below this difflib similarity ratio, a fuzzy match is rejected as too
# risky (would start matching genuinely different merchants).
#
# Raised from 0.72 -> 0.85 (overnight hardening pass): every genuine
# corpus-verified typo target (swigy->Swiggy, zomat->Zomato,
# flpkart->Flipkart, amazn->amazon) scores >=0.909, while short common
# English/Hindi words were clearing the old 0.72 bar purely by character
# overlap with an unrelated merchant/alias -- "jo" (from Hinglish "jo
# maine kiya") -> "Jio" at 0.80, "doing" -> "Domino's" (via the "domino"
# alias key) at 0.727. 0.85 sits in the clean gap between the highest
# observed false positive (0.80) and the lowest genuine typo (0.909).
FUZZY_THRESHOLD = 0.85

# Below this length, a query token is too short for substring/fuzzy
# matching to be a reliable merchant signal at all -- SequenceMatcher
# ratio and single-substring containment both become unreliable on very
# short strings, where common filler words coincidentally overlap with a
# merchant name ("don" from "don't" is a literal substring of
# "mcdonalds"). Real merchant references this short either match exactly
# (KNOWN_MERCHANTS already contains "Jio", "KFC", "LIC" etc.) or via the
# explicit alias table -- both unaffected by this floor, since it only
# gates steps 3 (substring) and 4 (fuzzy) below.
MIN_TOKEN_LEN_FOR_FUZZY_MATCH = 4


def _normalize(text: str) -> str:
    """Lowercase, strip, collapse whitespace, drop punctuation for comparison."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def resolve_merchant(raw: str | None) -> str | None:
    """
    Correct a raw merchant string extracted by Gemini against the known
    merchant list. Returns the canonical merchant name when confidently
    resolved, otherwise returns the original string unchanged (never None
    when given a non-empty input, never invents a merchant that doesn't
    exist in KNOWN_MERCHANTS unless it's an exact/substring/high-confidence
    fuzzy match).
    """
    if not raw or not raw.strip():
        return raw

    query_norm = _normalize(raw)

    # 1. Exact match (case-insensitive)
    for known in KNOWN_MERCHANTS:
        if _normalize(known) == query_norm:
            return known

    # 2. Alias table — explicit canonical mappings and known-ambiguous markers
    if query_norm in MERCHANT_ALIASES:
        alias = MERCHANT_ALIASES[query_norm]
        if alias is None:
            # Explicitly marked as ambiguous — two different merchants share
            # this bare word (e.g. "reliance" -> Reliance Digital or Smart).
            # Return the original string so the SQL LIKE clause can still
            # match on the full transaction_description, but we won't guess.
            return raw.strip()
        return alias

    # 3. Substring match (bidirectional) — handles "amazon" -> "Amazon India",
    #    "mcdonald" -> "McDonald's", "swiggy instamart" exact-ish phrasing.
    #    The "query_norm in known" direction is gated on a minimum query
    #    length: a short query token being CONTAINED IN a long merchant name
    #    is unreliable below that length ("don" is a literal substring of
    #    "mcdonalds" despite having no relation to McDonald's). The reverse
    #    direction ("known in query_norm") needs no such gate — its safety
    #    comes from the known merchant name's own length, not the query's.
    query_long_enough = len(query_norm) >= MIN_TOKEN_LEN_FOR_FUZZY_MATCH
    substring_hits = [
        known
        for known in KNOWN_MERCHANTS
        if (query_long_enough and query_norm in _normalize(known))
        or _normalize(known) in query_norm
    ]
    if len(substring_hits) == 1:
        return substring_hits[0]
    if len(substring_hits) > 1:
        # Multiple candidates share the substring. Only auto-resolve when
        # this is a genuine sub-brand relationship: one candidate's name is
        # itself a substring of every other candidate's name (e.g. "Swiggy"
        # is nested inside "Swiggy Instamart" -> safe to pick "Swiggy" as
        # the base brand).
        #
        # We deliberately do NOT use "shares a prefix with the query" as the
        # disambiguation signal — that incorrectly resolved "air" to
        # "Airtel" over "Air India", because "air" is a prefix of BOTH
        # ("air" -> "airindia", "air" -> "airtel") even though Air India and
        # Airtel are two completely unrelated companies. Picking the wrong
        # one silently is worse than a clean miss, so when no candidate is
        # nested inside all the others, we fall through to fuzzy matching
        # against the full original query instead of guessing.
        nested_base = None
        for candidate in substring_hits:
            candidate_norm = _normalize(candidate)
            if all(
                candidate_norm in _normalize(other)
                for other in substring_hits
            ):
                nested_base = candidate
                break
        if nested_base is not None:
            return nested_base
        # No clean nesting among the candidates — genuinely ambiguous across
        # unrelated merchants. Fall through to fuzzy matching below.

    # 4. Fuzzy match — catches typos. The candidate pool is the full known
    #    list PLUS the short canonical alias keys ("amazon", "flipkart",
    #    "swiggy"...). Fuzzing against the aliases too is what lets "amazn"
    #    resolve: difflib("amazn","amazon") ≈ 0.91, whereas "amazn" against the
    #    long canonical "amazon india" falls well under threshold. Ambiguous
    #    alias markers (value None) are skipped so a typo never resolves to a
    #    deliberately-unresolved bare word.
    candidates: list[tuple[str, str]] = [
        (_normalize(known), known) for known in KNOWN_MERCHANTS
    ]
    candidates += [
        (_normalize(alias), canonical)
        for alias, canonical in MERCHANT_ALIASES.items()
        # Single-word aliases only. Multi-word alias keys ("io fuel", "indian
        # oil bills") contain generic category words, and fuzzing against them
        # made a bare category word leak to a merchant ("fuel" ~ "io fuel" ≈
        # 0.73 -> IndianOil). Those compound keys are still resolved exactly via
        # the alias table (step 2); they just don't belong in the fuzzy pool.
        if canonical and " " not in _normalize(alias)
    ]

    best_match: str | None = None
    best_ratio = 0.0
    if query_long_enough:
        for compare, canonical in candidates:
            ratio = difflib.SequenceMatcher(None, query_norm, compare).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_match = canonical

    if best_match is not None and best_ratio >= FUZZY_THRESHOLD:
        return best_match

    # 5. No confident match — return the original string unchanged so the
    # SQL LIKE clause still has a chance (e.g. merchant words present in
    # transaction_description but not in our static KNOWN_MERCHANTS list).
    return raw.strip()
