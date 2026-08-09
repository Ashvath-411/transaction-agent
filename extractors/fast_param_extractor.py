"""
fast_param_extractor.py
-----------------------
Deterministic + RAG fast path for parameter extraction, tried BEFORE the
Gemini call in nodes/parameter_node.py. The whole point is to answer the
common, unambiguous queries ("show my dining transactions", "declines last
15 days", "amazon spends over 2000") without a model round-trip, and to
hand anything it can't fully account for back to the existing Gemini
extractor unchanged.

Three stages:

  Layer 1 (deterministic, on the raw query)
    - relative date phrases -> start_date / end_date (dateparser-style, but
      hand-rolled ranges anchored to today; dateparser is used for the
      single-token cases it is actually reliable at)
    - comparison amount phrases -> min_amount / max_amount
    - explicit debit/credit keywords -> transaction_type (Dr/Cr), reusing
      the same mapping normalize_response() already uses
    Everything Layer 1 matches is blanked out of a working copy of the query.

  Layer 2 (RAG, on what Layer 1 left behind)
    - one bge-small embedding index (same model as rag/embeddings.py) over
      the 11 canonical categories + their synonyms, the 53 known merchants +
      aliases, and a small set of decline_type / transaction_type phrases
    - n-grams of the masked query are embedded and matched per field, with a
      cosine floor AND a top-1/top-2 margin guard so near-duplicate
      merchants (Amazon India vs Amazon Pay, Swiggy vs Swiggy Instamart)
      don't resolve to the wrong one
    Whatever Layer 2 resolves is also blanked out.

  Fallback decision (after 1 + 2)
    - negation ("not amazon", "except food") that would flip the meaning of a
      matched entity -> defer to Gemini
    - an ordinal/superlative that implies single-record limit logic
      ("latest", "oldest", "first amazon") -> defer to Gemini (Layer 1/2
      don't own limit/sort)
    - any meaningful (non-filler) token still unaccounted for -> defer to
      Gemini and DISCARD the partial result (full re-extraction, no merge)
    - otherwise return the Layer 1 + Layer 2 merged TransactionFilters

Design constraints honoured here:
  * The merged result is run through the SAME normalize_response() +
    validate_response() the Gemini path uses, so merchant canonicalisation,
    category normalisation, type mapping and validation are identical
    regardless of which path produced the values.
  * Layer 1 and Layer 2 each run inside their own try/except. A *bug* in
    either layer (bad input, embedding hiccup, anything) is caught, logged,
    and the layer simply contributes nothing — the request then degrades to
    the next layer and ultimately to the proven Gemini path. A new fast-path
    bug must never break a request that used to work.
"""

from __future__ import annotations

import calendar
import logging
import re
import threading
from datetime import date, timedelta

from dateutil.relativedelta import relativedelta

# Month-name alternation, used to build the date-fragment grammar below.
_MONTH = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)
# First-three-letters -> month number. "september"[:3] == "sep", "sept"[:3] ==
# "sep", all abbreviations collapse cleanly.
_MONTH_NUM: dict[str, int] = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

from extractors.schema import TransactionFilters
from extractors.parameter_extractor import (
    CATEGORY_KEYWORD_MAP,
    VALID_CATEGORIES,
    _normalize_categories,
    normalize_response,
    validate_response,
)
from extractors.merchant_resolver import (
    KNOWN_MERCHANTS,
    MERCHANT_ALIASES,
    resolve_merchant,
)
from extractors.span_extractor import extract_spans
from rapidfuzz import fuzz, process

_KNOWN_MERCHANT_SET = set(KNOWN_MERCHANTS)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------

# Raw cosine floor for a Layer 2 match. NOTE: this is a raw normalized-
# embedding cosine, NOT the composite score the intent classifier thresholds
# at 0.90/0.70 — that metric is 0.6*score_ratio + 0.4*margin over RRF-fused
# results and lives on a different scale. For bge-small-en-v1.5, a genuine
# short-entity match lands ~0.62-0.80 and unrelated tokens ~0.35-0.50, so a
# 0.90 floor here would reject almost every real merchant token. Calibrated
# against the actual 53 merchants + 11 categories (see tests/); revisit if
# the merchant list changes materially.
L2_COSINE_FLOOR = 0.62

# Merchants get a LOWER floor than the semantic (category/decline) pass, because
# resolve_merchant() is a hard second gate behind the embedding: a gram only
# becomes a merchant if it ALSO exact/alias/substring/fuzzy(≥0.72)-matches a real
# merchant name. So the embedding here only has to say "close enough to bother
# checking". A one-letter typo like "amazn" lands at cosine ~0.60 (just under the
# semantic floor) yet fuzzy-resolves cleanly to Amazon India — this recovers that
# whole class of merchant typos without loosening the semantic pass.
L2_MERCHANT_FLOOR = 0.57

# Top-1 must beat the best DIFFERENT-valued entry by at least this margin.
# This is what stops "amazon" resolving arbitrarily between Amazon India and
# Amazon Pay — when two distinct merchants are within this band of each
# other, we decline rather than guess (and the query falls to Gemini if the
# token is otherwise unaccounted for).
L2_MARGIN = 0.05

# Longest n-gram (in tokens) considered for a Layer 2 match. Covers
# "swiggy instamart", "tata cliq", "reliance smart".
L2_MAX_NGRAM = 3

# RapidFuzz (0-100 scale) floor for the Layer 2 fuzzy-merchant fallback: a
# single leftover token that never cleared L2_MERCHANT_FLOOR (i.e. the
# embedding never even considered it close enough to a merchant to check)
# gets one more deterministic shot at a pure string-similarity match before
# becoming residue. Conservative by design -- see dev-split tuning note in
# KNOWN_ISSUES.md / SESSION_REPORT for how this value was chosen (tests/
# SPLIT_POLICY.md dev-only discipline: tuned against v1_dev/v2_dev, never
# against *_test.json).
L2_FUZZY_MERCHANT_FLOOR = 85


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

# Neutral words that carry no filter signal. If only these (plus resolved
# spans) remain, the fast path is complete and Gemini is skipped.
_FILLER: frozenset[str] = frozenset({
    "show", "me", "my", "mine", "i", "the", "a", "an", "is", "are", "was",
    "were", "please", "kindly", "can", "could", "would", "you", "want",
    "wanna", "need", "see", "view", "look", "list", "display", "give",
    "get", "got", "fetch", "pull", "tell", "all", "any", "some", "made",
    "do", "does", "did", "of", "for", "in", "on", "from", "to", "with",
    "at", "by", "and", "or", "about", "us", "there", "been", "have", "has",
    "why", "what", "how", "when", "which", "where", "who", "fro", "for", "rfo" , "rof",
    # "wat"/"wot" are both common typos of "what" but only "wat" is within
    # the fuzzy filler-typo edit-distance check's reach (single deletion of
    # "h"); "wot" (vowel swap + deletion) isn't, so it needs its own entry to
    # resolve identically to "what"/"wat" rather than forcing a Gemini defer.
    "wat", "wot",
    # generic activity nouns
    "transactions", "transaction", "txn", "txns", "payment", "payments",
    "charge", "charges", "order", "orders", "history", "activity",
    "account", "card", "cards", "recent", "spends",
    # Hinglish equivalents of the generic activity/spend nouns above -- carry
    # no SQL-filter meaning, same as "spends"/"spend". Without this, "kharcha"
    # ("expense"/"spending") was clearing the semantic category floor via
    # embedding proximity to "recharge" (cosine ~0.65) -- a cross-lingual
    # embedding artifact, not a real utilities signal -- and wrongly added
    # category="Utilities, Rent & Insurance" to plain queries like "dikhao
    # mera uber ka kharcha" ("show my uber spending").
    "kharcha", "kharch", "paisa", "paise",
    # generic decline words — they signal the decline intent, not the STAGE.
    # Without these, "declined transactions" wrongly matched a decline_type.
    "declined", "decline", "declines",
    # generic dispute words — they signal dispute intent, not a SQL filter.
    "dispute", "disputed", "chargeback", "fraud", "fraudulent",
    # dispute cold-start / conversational deictics (no SQL filter)
    "raise", "this", "that", "looks", "recognize", "recognise",
    # squashed contractions (see _squash_contractions)
    "dont", "didnt", "cant", "wont", "isnt", "arent", "wasnt", "werent",
    "havent", "hasnt", "hadnt", "wouldnt", "couldnt", "shouldnt", "theres",
    "its", "im",
    # e2e_resolution baseline (2026-07-25): common conversational words that
    # carry no SQL-filter meaning but were forcing an unnecessary Gemini
    # defer even when the real merchant/date/amount/category had already
    # resolved cleanly via Layer 1/2. NOTE: "limit" was considered and
    # deliberately EXCLUDED — it collides with the Layer 2 decline_type
    # phrase mapping ("limit exceeded" / "card limit exceeded" -> authorization,
    # see L2_PHRASES below); making it a filler/run-breaker would stop that
    # phrase from ever forming as a contiguous n-gram. "freeze" and "now"
    # were checked and have no such collision (used nowhere else in this
    # module) and are safe to add.
    "lately", "biggest", "thing", "paid", "times", "much", "am", "up",
    "only", "off", "gimme", "everything", "breakdown", "know", "clue",
    "legit", "definitely", "yeah", "yes", "authorised", "failures",
    "through", "bogus", "unauthorised", "fail", "challenge", "costs",
    "bump", "write", "convert", "emi", "freeze", "now",
    # Needed alongside _DISPUTE_RECOGNITION_NEGATION_RE so "not sure if i made
    # this X" actually resolves once the negation-defer is exempted: without
    # these, "sure"/"if" are left as unresolved residue and force a defer
    # anyway. Checked for collisions -- neither is used elsewhere as a
    # date/merchant/category/decline_type keyword in this module.
    "sure", "if",
})

# Superlative / ordinal words that imply single-record limit logic
# (Gemini's "ordinal-as-limit" rule: "latest amazon" -> limit=1). Layer 1/2
# don't own limit or sort, so any of these forces a Gemini re-extraction.
# "last"/"first" only survive to this check when Layer 1 did NOT consume
# them as part of a date phrase ("last month" is masked before we get here).
_SUPERLATIVE_CUES: frozenset[str] = frozenset({
    "first", "last", "latest", "oldest", "earliest", "newest",
})

# Negation that changes what a matched entity means.
_NEGATION_TOKENS: frozenset[str] = frozenset({
    "not", "except", "excluding", "excluded", "besides", "without", "n't",
})
_NEGATION_PHRASES: tuple[str, ...] = (
    "other than", "apart from", "instead of", "rather than",
)

# Negation phrasing that is CANONICAL dispute-opening language, not an
# entity-flip: "i don't recognise this netflix charge" negates the customer's
# recognition of the charge, not the already-matched merchant. Exempting these
# from the negation-defer check is intentionally scoped to intent == "dispute"
# only in _should_defer -- "show my spends not from amazon" (inquire) and
# "declines except from swiggy" (decline) must keep deferring, since there the
# negation genuinely does flip which merchant/filter is meant.
_DISPUTE_RECOGNITION_NEGATION_RE = re.compile(
    r"\b(?:don'?t|do\s+not|didn'?t|did\s+not)\s+recogni[sz]e\b"
    r"|\bnot\s+sure\s+if\s+i\s+made\b",
    re.IGNORECASE,
)


def _is_dispute_recognition_negation(raw_query: str) -> bool:
    return bool(_DISPUTE_RECOGNITION_NEGATION_RE.search(raw_query))


# decline_type is a closed 2-value enum (VALID_DECLINE_TYPES in
# extractors/parameter_extractor.py: "authentication"/"authorization").
# That makes "NOT authentication" / "weren't authorization" etc.
# unambiguous -- there is only one other value it can mean -- unlike a
# merchant/category negation, which needs a real EXCLUDE_* determination
# because the space of "everything else" isn't a 2-element set. Fix 3
# (KI-14 follow-up): previously ANY negation touching decline_type forced
# a full defer ("declines that weren't authorization" -> Gemini/Sarvam/Qwen
# call) even though the flip is pure control-flow, not classification.
_DECLINE_TYPE_FLIP = {"authentication": "authorization", "authorization": "authentication"}


def _try_decline_type_negation_flip(raw_query: str, merged: dict, intent: str) -> bool:
    """Deterministically resolve a decline_type negation by flipping to the
    other of the 2 valid values, IN PLACE on `merged`. Returns True if it
    fired.

    Deliberately narrow: only fires when decline_type is the ONLY field a
    negation could plausibly be scoping (merchant/merchants/min_amount/
    max_amount all absent) -- a query like "declines from amazon that
    weren't authorization" still defers via the normal negation-defer path,
    since which field the negation attaches to is no longer unambiguous
    from regex alone. Dates are allowed alongside (a date range is never
    what a "weren't X" phrase negates).
    """
    if intent != "decline":
        return False
    decline_type = merged.get("decline_type")
    if decline_type not in _DECLINE_TYPE_FLIP:
        return False
    if any(merged.get(k) is not None for k in
           ("merchant", "merchants", "min_amount", "max_amount")):
        return False
    if not _has_negation(raw_query):
        return False
    merged["decline_type"] = _DECLINE_TYPE_FLIP[decline_type]
    return True


# "most recent" is checked as a phrase (not in _SUPERLATIVE_CUES) since
# "recent" alone is too weak a signal on its own (c.f. _FILLER handling
# elsewhere in this module) but "most recent" specifically is exactly the
# ordinal-as-limit idiom documented in prompts/parameter_extraction_
# prompt.txt's "Ordinal-as-limit" section.
_MOST_RECENT_RE = re.compile(r"\bmost\s+recent\b", re.IGNORECASE)
_SUPERLATIVE_ASC = frozenset({"first", "oldest", "earliest"})
_SUPERLATIVE_DESC = frozenset({"last", "latest", "newest"})


def _extract_superlative_limit(masked: str, raw_query: str) -> tuple[dict, str]:
    """Ordinal-as-limit (Fix 3 / KI-14 follow-up): "the last X" / "the first
    X" / "most recent X" / "oldest X" etc., WITHOUT an accompanying explicit
    count, is a single-record lookup -- limit=1 with the matching sort_order
    -- per prompts/parameter_extraction_prompt.txt's own documented
    "Ordinal-as-limit" rule (already what Gemini/Sarvam/Qwen are instructed
    to do for these exact phrasings). Previously Layer 1/2 didn't own
    limit/sort at all, so ANY superlative cue forced a full model-extraction
    defer just to apply this one deterministic transformation.

    Guarded by the SAME explicit-count check _should_defer already applies
    (_EXPLICIT_COUNT_RE on the RAW query) so "last 5 transactions" (a literal
    count, not ordinal-as-limit) is left untouched and still handled by the
    existing explicit-count defer path.

    Returns ({} , masked) unchanged if no unambiguous cue is found -- the
    existing _should_defer superlative check remains the safety net for
    anything this doesn't confidently resolve (e.g. two cues in one query).
    """
    if _EXPLICIT_COUNT_RE.search(raw_query):
        return {}, masked

    m = _MOST_RECENT_RE.search(masked)
    if m:
        return {"limit": 1, "sort_order": "DESC"}, _blank(masked, m.start(), m.end())

    for match in re.finditer(r"[a-z]+", masked.lower()):
        word = match.group(0)
        if word in _SUPERLATIVE_ASC:
            return {"limit": 1, "sort_order": "ASC"}, _blank(masked, match.start(), match.end())
        if word in _SUPERLATIVE_DESC:
            return {"limit": 1, "sort_order": "DESC"}, _blank(masked, match.start(), match.end())

    return {}, masked

# transaction_type keyword -> canonical. Mirrors the mapping in
# parameter_extractor.normalize_response() and the extraction prompt's
# "Dr -> debit/spend/purchase, Cr -> credit/refund/reversal". "cashback" is
# deliberately NOT here — it is a category, resolved in Layer 2.
_TXN_TYPE_KEYWORDS: dict[str, str] = {
    "debit": "Dr", "debits": "Dr", "spend": "Dr", "spends": "Dr",
    "spending": "Dr", "spent": "Dr", "purchase": "Dr", "purchases": "Dr",
    "dr": "Dr",
    "credit": "Cr", "credits": "Cr", "refund": "Cr", "refunds": "Cr",
    "refunded": "Cr", "reversal": "Cr", "reversals": "Cr", "reversed": "Cr",
    "cr": "Cr",
}

# Layer 2 semantic phrases for decline_type (only applied for decline intent).
# The abbreviations are load-bearing for the "only that type is shown" principle
# in the decline flow: "authz" must resolve to authorization (it otherwise embeds
# nearer "authentication" and silently mis-types), "authn"/"auth" to
# authentication. Exact-string phrases give a cosine-1.0 anchor that clears the
# L2 margin guard.
_DECLINE_PHRASES: dict[str, str] = {
    "authentication": "authentication",
    "authn": "authentication",
    "auth": "authentication",
    "authz": "authorization",
    "otp failed": "authentication",
    "otp not entered": "authentication",
    "otp expired": "authentication",
    "3d secure failed": "authentication",
    "3ds failed": "authentication",
    "verification failed": "authentication",
    "bank app verification": "authentication",
    "authorization": "authorization",
    "insufficient credit": "authorization",
    "insufficient funds": "authorization",
    "limit exceeded": "authorization",
    "card limit exceeded": "authorization",
    "issuer declined": "authorization",
    "blocked by issuer": "authorization",
}

# Small transaction_type phrase set for the semantic cases Layer 1's exact
# keyword list misses ("reimbursement" -> Cr). Layer 1 catches the common ones.
_TXN_TYPE_PHRASES: dict[str, str] = {
    "debit": "Dr", "purchase": "Dr", "money spent": "Dr",
    "credit": "Cr", "refund": "Cr", "reversal": "Cr", "reimbursement": "Cr",
}


# ---------------------------------------------------------------------------
# Layer 1 — deterministic
# ---------------------------------------------------------------------------

def _blank(text: str, start: int, end: int) -> str:
    """Replace text[start:end] with spaces, preserving length/positions."""
    return text[:start] + (" " * (end - start)) + text[end:]


# A currency amount with optional ₹/rs/inr PREFIX and/or SUFFIX and a
# k/thousand/lakh magnitude word. Captures group1 = digits, group2 = magnitude.
# Trailing currency ("2500rs", "6000 inr", "1.5k rupees", "2000/-") is matched
# but not captured, so "above 2500rs and below 6000rs" parses cleanly.
_CUR = r"(?:₹|rs\.?|inr|rupees|/-)"
_NUM = (
    rf"(?:{_CUR})?\s*(\d[\d,]*(?:\.\d+)?)\s*"
    rf"(k|thousand|lakh|lakhs|cr|crore|crores)?\s*(?:{_CUR})?"
)

# A number that is NOT immediately followed by a month name, so a date bound
# ("30 june") is never eaten as an amount. Shared date/amount prepositions
# ("from", "up to") are deliberately kept OUT of the amount cues below and left
# to the date grammar; the amount cues here are ones that only ever precede a
# number ("above", "under", "between").
_NOT_DATE = rf"(?!\s+(?:{_MONTH})\b)"

# Range / exact define BOTH bounds — matched first, and if either hits we stop.
# "between" only (NOT "from", which is a date-range preposition).
_RANGE_AMT_RE = re.compile(
    rf"between\s+{_NUM}\s+(?:and|to|-|–)\s+{_NUM}{_NOT_DATE}", re.IGNORECASE
)
_EXACT_AMT_RE = re.compile(
    rf"(?:exactly|equal to)\s+{_NUM}{_NOT_DATE}", re.IGNORECASE
)
# Min and max cues are searched INDEPENDENTLY so a floor and a ceiling can
# co-occur in one query ("above 2500 and below 6000", "over 1k under 5k").
_MAX_AMT_RE = re.compile(
    rf"(?:under|below|less than|lesser than|no more than|not more than|"
    rf"at most|maximum|max|within)\s+{_NUM}{_NOT_DATE}",
    re.IGNORECASE,
)
_MIN_AMT_RE = re.compile(
    rf"(?:over|above|more than|greater than|no less than|not less than|"
    rf"at least|atleast|minimum|min|starting from|starting at|exceeding|"
    rf"in excess of)\s+{_NUM}{_NOT_DATE}",
    re.IGNORECASE,
)
# Trailing "+" floor: "2000+ transactions", "over 5000+".
_PLUS_AMT_RE = re.compile(rf"{_NUM}\s*\+", re.IGNORECASE)

_MAGNITUDE = {
    "k": 1_000, "thousand": 1_000,
    "lakh": 100_000, "lakhs": 100_000,
    "cr": 10_000_000, "crore": 10_000_000, "crores": 10_000_000,
}


def _parse_number(numstr: str, suffix: str | None) -> float:
    value = float(numstr.replace(",", ""))
    if suffix:
        value *= _MAGNITUDE.get(suffix.lower(), 1)
    return value


def _extract_amounts(query: str) -> tuple[dict, str]:
    """min_amount / max_amount from comparison phrases. Masks matched spans.

    Handles a floor and ceiling TOGETHER ("above 2500rs and below 6000rs") —
    the two cues are matched independently so both survive. A bare amount with
    no comparison cue ("₹2000") is deliberately left as residue: we can't tell
    whether it's a floor, ceiling, or exact match, so Gemini decides.
    """
    out: dict = {}
    masked = query

    # 1. Explicit two-sided forms define both bounds; if one matches we're done.
    m = _RANGE_AMT_RE.search(masked)
    if m:
        try:
            a = _parse_number(m.group(1), m.group(2))
            b = _parse_number(m.group(3), m.group(4))
            out["min_amount"], out["max_amount"] = sorted((a, b))
            return out, _blank(masked, m.start(), m.end())
        except (ValueError, AttributeError):
            pass
    m = _EXACT_AMT_RE.search(masked)
    if m:
        try:
            v = _parse_number(m.group(1), m.group(2))
            out["min_amount"] = out["max_amount"] = v
            return out, _blank(masked, m.start(), m.end())
        except (ValueError, AttributeError):
            pass

    # 2. Independent min + max cues (may co-occur). Max first so its span is
    #    masked before the min search, and vice-versa.
    m = _MAX_AMT_RE.search(masked)
    if m:
        try:
            out["max_amount"] = _parse_number(m.group(1), m.group(2))
            masked = _blank(masked, m.start(), m.end())
        except (ValueError, AttributeError):
            pass
    m = _MIN_AMT_RE.search(masked)
    if m:
        try:
            out["min_amount"] = _parse_number(m.group(1), m.group(2))
            masked = _blank(masked, m.start(), m.end())
        except (ValueError, AttributeError):
            pass
    if "min_amount" not in out:
        m = _PLUS_AMT_RE.search(masked)
        if m:
            try:
                out["min_amount"] = _parse_number(m.group(1), m.group(2))
                masked = _blank(masked, m.start(), m.end())
            except (ValueError, AttributeError):
                pass
    return out, masked


def _extract_transaction_type(query: str) -> tuple[dict, str]:
    """Explicit debit/credit keyword -> Dr/Cr. Masks the matched word."""
    out: dict = {}
    masked = query
    for m in re.finditer(r"[a-z]+", masked.lower()):
        word = m.group(0)
        if word in _TXN_TYPE_KEYWORDS:
            out["transaction_type"] = _TXN_TYPE_KEYWORDS[word]
            masked = _blank(masked, m.start(), m.end())
            break
    return out, masked


# ── Absolute-date fragment grammar ──────────────────────────────────────────
# A single date-ish fragment at any granularity. Ordered longest-first so the
# alternation prefers a full "30 august 2025" over the bare "august"/"2025"
# tails. No capturing groups inside (only ?:) so a wrapping (…) is group(1).
_FRAG = (
    r"(?:"
    r"(?:19|20)\d\d-\d{1,2}-\d{1,2}"
    r"|\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}"
    r"|\d{1,2}[/.]\d{4}"
    rf"|\d{{1,2}}(?!\d)(?:st|nd|rd|th)?\s+(?:{_MONTH})(?:\s+(?:(?:19|20)\d\d|\d{{2}}(?!\d)))?"
    rf"|(?:{_MONTH})\s+\d{{1,2}}(?!\d)(?:st|nd|rd|th)?(?:,?\s+(?:(?:19|20)\d\d|\d{{2}}(?!\d)))?"
    rf"|(?:{_MONTH})\s+(?:19|20)\d\d"
    rf"|(?:19|20)\d\d\s+(?:{_MONTH})"          # <-- NEW: "2025 july"
    rf"|(?:{_MONTH})" # august
    r"|(?:19|20)\d\d"                                                      # 2025
    r")"
)

# Every fragment capture is \b-anchored on BOTH sides. Without the trailing \b,
# the bare month alternative "dec" matches inside "declined"/"december" inside
# words, and "jan" inside "january-sale" etc. The boundary makes a fragment
# only match a whole word run.
_D_RANGE_RE = re.compile(
    rf"(?:from|between)\s+\b({_FRAG})\b\s+(?:to|till|until|through|thru|and|[-–—])\s+\b({_FRAG})\b",
    re.IGNORECASE,
)
_D_RANGE2_RE = re.compile(  # bare "A to B" / "A - B" with no leading from/between
    rf"\b({_FRAG})\b\s*(?:to|till|until|through|thru|[-–—])\s*\b({_FRAG})\b",
    re.IGNORECASE,
)
_D_SINCE_RE = re.compile(
    rf"(?:since|after|starting\s+from)\s+\b({_FRAG})\b", re.IGNORECASE)
_D_BEFORE_RE = re.compile(
    rf"(?:before|until|till|up\s*to|upto|by|through|thru)\s+\b({_FRAG})\b", re.IGNORECASE)
_D_ON_RE = re.compile(
    rf"(?:on|in|during|for|month\s+of|of|from)\s+\b({_FRAG})\b", re.IGNORECASE)
_D_LASTMONTH_RE = re.compile(
    rf"(?:last|previous|prev)\s+\b((?:{_MONTH})(?:\s+(?:19|20)\d\d)?)\b", re.IGNORECASE)
_D_BARE_RE = re.compile(rf"\b({_FRAG})\b", re.IGNORECASE)

# Bare lone month words that are also common English words — only treated as a
# date when qualified (day/year/preposition), never on their own.
_AMBIGUOUS_BARE_MONTHS: frozenset[str] = frozenset({"may", "march", "mar"})


def _mnum(name: str) -> int:
    return _MONTH_NUM[name[:3]]


def _two_digit_year(raw: str) -> int:
    """Normalize a year token to a full year: '26' -> 2026, '2025' -> 2025.
    Two-digit years are always this century (a card history is never 19xx)."""
    year = int(raw)
    return year + 2000 if year < 100 else year


def _month_span(year: int, month: int) -> tuple[date, date]:
    last = calendar.monthrange(year, month)[1]
    return date(year, month, 1), date(year, month, last)


def _resolve_year(today: date, month: int, day: int = 1) -> int | None:
    """Year for a date with no explicit year: the most recent PAST occurrence
    (a transaction history only ever looks backward)."""
    try:
        candidate = date(today.year, month, day)
    except ValueError:
        return None
    return today.year - 1 if candidate > today else today.year


def _span_from_fragment(frag: str, today: date) -> tuple[date, date] | None:
    """Parse one date fragment into an inclusive (start, end) span reflecting
    its granularity: a day -> that day; a month -> the whole month; a year ->
    the whole year. Returns None if it isn't a parseable date."""
    frag = frag.strip().lower()

    m = re.fullmatch(r"((?:19|20)\d\d)-(\d{1,2})-(\d{1,2})", frag)  # ISO
    if m:
        try:
            d = date(int(m[1]), int(m[2]), int(m[3]))
            return d, d
        except ValueError:
            return None

    m = re.fullmatch(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})", frag)  # d/m/y (DMY)
    if m:
        a, b, y = int(m[1]), int(m[2]), int(m[3])
        if y < 100:
            y += 2000
        for day, mon in ((a, b), (b, a)):  # prefer day-first, fall back to m/d
            try:
                d = date(y, mon, day)
                return d, d
            except ValueError:
                continue
        return None

    m = re.fullmatch(r"(\d{1,2})[/.](\d{4})", frag)  # m/y
    if m and 1 <= int(m[1]) <= 12:
        return _month_span(int(m[2]), int(m[1]))

    m = re.fullmatch(  # 30 august 2025 / 30th aug / 30 aug 26
        rf"(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH})(?:\s+(\d{{2,4}}))?", frag)
    if m:
        day, mon = int(m[1]), _mnum(m[2])
        year = _two_digit_year(m[3]) if m[3] else _resolve_year(today, mon, day)
        if year is None:
            return None
        try:
            d = date(year, mon, day)
            return d, d
        except ValueError:
            return None

    m = re.fullmatch(  # august 30th 2025 / aug 30 / aug 30 26
        rf"({_MONTH})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s+(\d{{2,4}}))?", frag)
    if m:
        mon, day = _mnum(m[1]), int(m[2])
        year = _two_digit_year(m[3]) if m[3] else _resolve_year(today, mon, day)
        if year is None:
            return None
        try:
            d = date(year, mon, day)
            return d, d
        except ValueError:
            return None

    m = re.fullmatch(rf"({_MONTH})\s+((?:19|20)\d\d)", frag)  # august 2025
    if m:
        return _month_span(int(m[2]), _mnum(m[1]))

    m = re.fullmatch(rf"((?:19|20)\d\d)\s+({_MONTH})", frag)  # 2025 august
    if m:
        return _month_span(int(m[1]), _mnum(m[2]))
    
    m = re.fullmatch(rf"({_MONTH})", frag)  # bare month -> most recent past month
    if m:
        mon = _mnum(m[1])
        year = _resolve_year(today, mon)
        return _month_span(year, mon) if year is not None else None

    m = re.fullmatch(r"(19|20)\d\d", frag)  # bare year
    if m:
        y = int(frag)
        return date(y, 1, 1), date(y, 12, 31)

    return None


def _extract_dates(query: str, today: date) -> tuple[dict, str]:
    """All date phrases -> start_date/end_date (inclusive ISO). Masks the span.

    Order: relative phrases ("last month", "last 30 days") first, then absolute
    ranges ("from 30 aug 2025 to jan 2026"), open-ended bounds ("since june",
    "before 2025"), then a single calendar point / month / year. Anything that
    still can't be parsed is left as residue for Gemini.
    """
    q = query.lower()

    def iso(d: date) -> str:
        return d.isoformat()

    def result(start: date | None, end: date | None, s: int, e: int):
        out: dict = {}
        if start is not None:
            out["start_date"] = iso(start)
        if end is not None:
            out["end_date"] = iso(end)
        return out, _blank(query, s, e)

    # ── 1. Relative phrases (hand-computed ranges) ────────────────────────
    def last_n_days(m):
        return today - timedelta(days=int(m.group(1))), today

    def last_n_weeks(m):
        return today - timedelta(weeks=int(m.group(1))), today

    def last_n_months(m):
        return today - relativedelta(months=int(m.group(1))), today

    def last_n_years(m):
        return today - relativedelta(years=int(m.group(1))), today

    def n_ago(unit):
        def handler(m):
            raw = m.group(1)
            n = 1 if raw in ("a", "an", "one", None) else int(raw)
            delta = {
                "day": timedelta(days=n), "week": timedelta(weeks=n),
                "month": relativedelta(months=n), "year": relativedelta(years=n),
            }[unit]
            return today - delta, today
        return handler

    def this_week(_m):
        return today - timedelta(days=today.weekday()), today

    def last_week(_m):
        return today - timedelta(days=7), today - timedelta(days=1)

    def this_month(_m):
        return today.replace(day=1), today

    def last_month(_m):
        last_prev = today.replace(day=1) - timedelta(days=1)
        return last_prev.replace(day=1), last_prev

    def this_year(_m):
        return today.replace(month=1, day=1), today

    def last_year(_m):
        y = today.year - 1
        return date(y, 1, 1), date(y, 12, 31)

    def this_quarter(_m):
        q0 = (today.month - 1) // 3
        return date(today.year, q0 * 3 + 1, 1), today

    def last_quarter(_m):
        q0 = (today.month - 1) // 3
        last_prev = date(today.year, q0 * 3 + 1, 1) - timedelta(days=1)
        lq = (last_prev.month - 1) // 3
        return date(last_prev.year, lq * 3 + 1, 1), last_prev

    def yesterday(_m):
        d = today - timedelta(days=1)
        return d, d

    def day_before_yesterday(_m):
        d = today - timedelta(days=2)
        return d, d

    def today_only(_m):
        return today, today

    relative: tuple[tuple[re.Pattern, object], ...] = (
        (re.compile(r"\b(?:last|past|previous|prev)\s+(\d{1,3})\s+days?\b"), last_n_days),
        (re.compile(r"\b(?:last|past|previous|prev)\s+(\d{1,3})\s+weeks?\b"), last_n_weeks),
        (re.compile(r"\b(?:last|past|previous|prev)\s+(\d{1,3})\s+months?\b"), last_n_months),
        (re.compile(r"\b(?:last|past|previous|prev)\s+(\d{1,3})\s+years?\b"), last_n_years),
        (re.compile(r"\b(a|an|one|\d{1,3})\s+days?\s+ago\b"), n_ago("day")),
        (re.compile(r"\b(a|an|one|\d{1,3})\s+weeks?\s+ago\b"), n_ago("week")),
        (re.compile(r"\b(a|an|one|\d{1,3})\s+months?\s+ago\b"), n_ago("month")),
        (re.compile(r"\b(a|an|one|\d{1,3})\s+years?\s+ago\b"), n_ago("year")),
        (re.compile(r"\bday\s+before\s+yesterday\b"), day_before_yesterday),
        (re.compile(r"\bthis\s+week\b"), this_week),
        (re.compile(r"\b(?:last|past|previous|prev)\s+week\b"), last_week),
        (re.compile(r"\b(?:this|current)\s+month\b|\bmonth\s+to\s+date\b|\bmtd\b"), this_month),
        (re.compile(r"\b(?:last|past|previous|prev)\s+month\b"), last_month),
        (re.compile(r"\b(?:this|current)\s+quarter\b"), this_quarter),
        (re.compile(r"\b(?:last|past|previous|prev)\s+quarter\b"), last_quarter),
        (re.compile(r"\b(?:this|current)\s+year\b|\byear\s+to\s+date\b|\bytd\b"), this_year),
        (re.compile(r"\b(?:last|past|previous|prev)\s+year\b"), last_year),
        (re.compile(r"\byesterday\b"), yesterday),
        (re.compile(r"\btoday\b"), today_only),
    )
    for pattern, handler in relative:
        m = pattern.search(q)
        if m:
            start, end = handler(m)
            return result(start, end, m.start(), m.end())

    # ── 2. "last <month>" (e.g. "last june") ──────────────────────────────
    m = _D_LASTMONTH_RE.search(q)
    if m:
        span = _span_from_fragment(m.group(1), today)
        if span:
            return result(span[0], span[1], m.start(), m.end())

    # ── 3. Absolute range: "from A to B" / "between A and B" / "A to B" ────
    for rx in (_D_RANGE_RE, _D_RANGE2_RE):
        m = rx.search(q)
        if not m:
            continue
        a = _span_from_fragment(m.group(1), today)
        b = _span_from_fragment(m.group(2), today)
        if a and b:
            start = min(a[0], b[0])
            end = max(a[1], b[1])
            return result(start, end, m.start(), m.end())

    # ── 4. Open-ended: "since/after/from A" -> [A, today] ─────────────────
    m = _D_SINCE_RE.search(q)
    if m:
        span = _span_from_fragment(m.group(1), today)
        if span:
            return result(span[0], today, m.start(), m.end())

    # ── 5. Open-ended: "before/until A" -> [None, A.end] ──────────────────
    m = _D_BEFORE_RE.search(q)
    if m:
        span = _span_from_fragment(m.group(1), today)
        if span:
            return result(None, span[1], m.start(), m.end())

    # ── 6. Prepositioned single point: "on/in/during A" ───────────────────
    m = _D_ON_RE.search(q)
    if m:
        span = _span_from_fragment(m.group(1), today)
        if span:
            return result(span[0], span[1], m.start(), m.end())

    # ── 7. Bare fragment anywhere (skip lone ambiguous month words) ───────
    for m in _D_BARE_RE.finditer(q):
        frag = m.group(1).strip().lower()
        if frag in _AMBIGUOUS_BARE_MONTHS:
            continue
        span = _span_from_fragment(frag, today)
        if span:
            return result(span[0], span[1], m.start(), m.end())

    return {}, query


def _layer1(query: str, today: date) -> tuple[dict, str]:
    """Run all deterministic extractors, threading the masked query through.

    Amounts run BEFORE dates on purpose: a comparison cue claims its number
    first ("above 2000" -> min_amount), so a bare 20xx that IS an amount can
    never be misread as a year by the date parser. A bare 20xx with no amount
    cue then correctly falls to the date parser as a year.
    """
    out: dict = {}
    masked = query

    amounts, masked = _extract_amounts(masked)
    out.update(amounts)

    dates, masked = _extract_dates(masked, today)
    out.update(dates)

    ttype, masked = _extract_transaction_type(masked)
    out.update(ttype)

    return out, masked


# ---------------------------------------------------------------------------
# Layer 2 — RAG index (lazy, built once)
# ---------------------------------------------------------------------------

_INDEX_ENTRIES: list[tuple[str, str, str]] | None = None  # (surface, field, value)
_INDEX_MATRIX = None      # numpy (N, D) of normalized embeddings
_MERCHANT_MASK = None     # numpy bool (N,): True where entry is a merchant
_SEMANTIC_MASK = None     # numpy bool (N,): True for category/decline/txn


def _build_index():
    import numpy as np
    from rag.embeddings import generate_embeddings

    entries: list[tuple[str, str, str]] = []

    # Categories: canonical names + synonyms, all tagged with the canonical.
    for canonical in VALID_CATEGORIES:
        entries.append((canonical, "category", canonical))
    for synonym, canonical in CATEGORY_KEYWORD_MAP.items():
        entries.append((synonym, "category", canonical))

    # Merchants: the 53 known names + colloquial aliases (skip the None
    # ambiguity markers). These are used ONLY as an embedding floor gate to
    # decide "this n-gram names a merchant"; the canonical value comes from
    # resolve_merchant(), which handles aliases, base/sub-brand nesting
    # (Swiggy vs Swiggy Instamart) and typos far better than a raw cosine
    # margin does.
    for merchant in KNOWN_MERCHANTS:
        entries.append((merchant, "merchant", merchant))
    for alias, canonical in MERCHANT_ALIASES.items():
        if canonical:
            entries.append((alias, "merchant", canonical))

    for phrase, label in _DECLINE_PHRASES.items():
        entries.append((phrase, "decline_type", label))
    for phrase, label in _TXN_TYPE_PHRASES.items():
        entries.append((phrase, "transaction_type", label))

    matrix = np.array(generate_embeddings([e[0] for e in entries]), dtype="float32")
    fields = np.array([e[1] for e in entries])
    merchant_mask = fields == "merchant"
    semantic_mask = ~merchant_mask
    return entries, matrix, merchant_mask, semantic_mask


_INDEX_LOCK = threading.Lock()


def _ensure_index() -> None:
    """Build the Layer-2 embedding index once. Thread-safe: concurrent first
    callers (live ASGI server, cold start) must not both build, and must never
    read a half-assigned index — so we build under a lock and publish the
    sentinel global (_INDEX_ENTRIES) LAST, after the matrix/masks are set."""
    global _INDEX_ENTRIES, _INDEX_MATRIX, _MERCHANT_MASK, _SEMANTIC_MASK

    # Fast path — already warm, no lock needed.
    if _INDEX_ENTRIES is not None:
        return

    with _INDEX_LOCK:
        if _INDEX_ENTRIES is not None:
            return
        entries, matrix, merchant_mask, semantic_mask = _build_index()
        _INDEX_MATRIX = matrix
        _MERCHANT_MASK = merchant_mask
        _SEMANTIC_MASK = semantic_mask
        _INDEX_ENTRIES = entries  # published last: gates the lock-free check


_LIST_SEPARATOR_RE = re.compile(r"[,;]")


def _ngrams(masked: str) -> list[tuple[str, list[str], int, int]]:
    """(surface, tokens, char_start, char_end) for every n-gram (up to
    L2_MAX_NGRAM) that lies entirely within a contiguous run of NON-filler
    tokens.

    Grams are restricted to filler-free runs on purpose: a gram that spans a
    filler word ("netflix and swiggy", "swiggy instamart orders") embeds as a
    meaningless blob that can spuriously match a category, and it also lets a
    multi-word gram swallow a filler token during masking. Since none of the
    53 merchant names contain a filler word internally, this never splits a
    real merchant phrase ("amazon pay", "swiggy instamart", "tata cliq" all
    survive).

    Runs also break on a comma/list-separator between two tokens (e.g.
    "shopping, groceries and dining"), the same way they break on a filler
    word — otherwise two adjacent-but-distinct list items ("shopping,
    groceries") fuse into one meaningless bigram that can spuriously outrank
    the correct unigram matches (KI-1)."""
    lowered = masked.lower()
    tokens: list[tuple[str, int, int]] = [
        (m.group(0).lower(), m.start(), m.end())
        for m in re.finditer(r"[a-z0-9+]+", lowered)
    ]

    # Split into maximal runs of consecutive non-filler tokens with no
    # comma/list-separator between them.
    runs: list[list[tuple[str, int, int]]] = []
    current: list[tuple[str, int, int]] = []
    prev_end: int | None = None
    for tok in tokens:
        word, start, end = tok
        if prev_end is not None and _LIST_SEPARATOR_RE.search(lowered, prev_end, start):
            if current:
                runs.append(current)
                current = []
        if word in _FILLER:
            if current:
                runs.append(current)
                current = []
        else:
            current.append(tok)
        prev_end = end
    if current:
        runs.append(current)

    grams: list[tuple[str, list[str], int, int]] = []
    for run in runs:
        for n in range(min(L2_MAX_NGRAM, len(run)), 0, -1):
            for i in range(len(run) - n + 1):
                window = run[i:i + n]
                words = [w for w, _, _ in window]
                surface = " ".join(words)
                grams.append((surface, words, window[0][1], window[-1][2]))
    return grams


# Candidate pool for the RapidFuzz fallback (Pass 1b below): canonical
# merchant names plus single-word aliases, same restriction merchant_
# resolver.py's own difflib fuzzy pool uses (multi-word alias keys like "io
# fuel" contain generic category words that would false-positive-match on
# their own).
_FUZZY_MERCHANT_POOL: tuple[str, ...] = tuple(KNOWN_MERCHANTS) + tuple(
    alias for alias, canonical in MERCHANT_ALIASES.items()
    if canonical and " " not in alias
)


def _fuzzy_correct_merchant(surface: str) -> tuple[str, float] | None:
    """RapidFuzz string-similarity fallback for a merchant-shaped token that
    the Layer 2 embedding pass didn't even consider close enough to check
    (merchant_peak < L2_MERCHANT_FLOOR) -- catches typos too garbled to
    embed near the real word ("mimytrp" -> MakeMyTrip) but still close
    enough character-for-character. The corrected text is still required to
    pass through resolve_merchant() + _KNOWN_MERCHANT_SET, the same
    validation gate every other merchant-write site in this module uses --
    RapidFuzz only proposes a correction, it never bypasses validation.

    Returns (canonical, score_0_to_1) so callers can record it as this
    field's confidence (Phase 6 per-field confidence tracking)."""
    match = process.extractOne(
        surface, _FUZZY_MERCHANT_POOL, scorer=fuzz.ratio,
        score_cutoff=L2_FUZZY_MERCHANT_FLOOR,
    )
    if match is None:
        return None
    corrected_text, score = match[0], match[1]
    canonical = resolve_merchant(corrected_text)
    if canonical not in _KNOWN_MERCHANT_SET:
        return None
    return canonical, score / 100.0


def _layer2(masked: str, intent: str) -> tuple[dict, str, dict]:
    """Resolve merchant / category / decline_type via embedding lookup on the
    masked query. Returns (partial dict, further-masked query, field_confidence)
    -- field_confidence (Phase 6) maps each resolved TransactionFilters field
    name to the raw similarity score (cosine 0-1, or RapidFuzz score/100 for
    the Pass 1b fallback) that resolved it; a list-valued field's confidence
    is the MIN across its contributing items (the whole field only counts as
    confidently resolved if every item in it does)."""
    import numpy as np

    _ensure_index()
    grams = _ngrams(masked)
    if not grams:
        return {}, masked, {}

    from rag.embeddings import generate_embeddings

    gram_vecs = np.array(
        generate_embeddings([g[0] for g in grams]), dtype="float32"
    )
    # Cosine == dot product (both sides are L2-normalized).
    sims = gram_vecs @ _INDEX_MATRIX.T  # (num_grams, num_entries)
    merchant_cols = np.where(_MERCHANT_MASK)[0]
    semantic_cols = np.where(_SEMANTIC_MASK)[0]

    def longest_first(indices: list[int]) -> list[int]:
        return sorted(
            indices,
            key=lambda gi: (len(grams[gi][1]), float(sims[gi].max())),
            reverse=True,
        )

    accepted: list[tuple[str, str, int, int, float]] = []  # (field, value, cstart, cend, confidence)
    consumed_spans: list[tuple[int, int]] = []

    def overlaps(cstart: int, cend: int) -> bool:
        return any(not (cend <= s or cstart >= e) for s, e in consumed_spans)

    # ── Pass 1 — merchants first ──────────────────────────────────────────
    # Merchants are specific named entities and must win token ownership over
    # a broader semantic match. Otherwise a semantic bigram ("rapidio rides"
    # -> Transportation) swallows the token that would have resolved to the
    # merchant ("rapidio" -> Rapido). The embedding only gates "close enough
    # to some merchant to bother checking"; resolve_merchant() produces the
    # canonical value and REFUSES genuinely ambiguous bare words ("reliance",
    # "apollo"), which come back unchanged and are dropped -> residue.
    for gi in longest_first(list(range(len(grams)))):
        surface, _words, cstart, cend = grams[gi]
        if overlaps(cstart, cend):
            continue
        if len(_words) == 1 and surface in _MERCHANT_STOPWORDS:
            continue
        row = sims[gi]
        merchant_peak = float(row[merchant_cols].max()) if merchant_cols.size else 0.0
        if merchant_peak < L2_MERCHANT_FLOOR:
            continue
        cand = resolve_merchant(surface)
        if cand in _KNOWN_MERCHANT_SET:
            accepted.append(("merchant", cand, cstart, cend, merchant_peak))
            consumed_spans.append((cstart, cend))

    # ── Pass 1b — RapidFuzz fallback for merchant candidates the embedding
    # pass never even considered (merchant_peak < L2_MERCHANT_FLOOR) ────────
    # Single-word tokens only -- this is a spell-correction net, not a
    # semantic matcher, and multi-word junk phrases fuzzy-matching a short
    # merchant name is exactly the false-positive class L2_FUZZY_MERCHANT_
    # FLOOR is calibrated to avoid. Only runs on grams Pass 1 left unconsumed
    # (both "never checked" and "checked, embedding-passed, but resolve_
    # merchant() rejected" land here identically -- both are still residue
    # otherwise).
    for gi in longest_first(list(range(len(grams)))):
        surface, _words, cstart, cend = grams[gi]
        if len(_words) != 1 or overlaps(cstart, cend):
            continue
        if surface in _MERCHANT_STOPWORDS or surface in _FILLER:
            continue
        fuzzy_result = _fuzzy_correct_merchant(surface)
        if fuzzy_result is not None:
            cand, fuzzy_conf = fuzzy_result
            accepted.append(("merchant", cand, cstart, cend, fuzzy_conf))
            consumed_spans.append((cstart, cend))

    # ── Pass 2 — semantic fields on what merchants left ───────────────────
    # Dispute only consumes merchant; skip category/decline_type embedding so
    # cold-start phrases ("don't recognize") don't spuriously match categories.
    if semantic_cols.size and intent != "dispute":
        for gi in longest_first(list(range(len(grams)))):
            surface, _words, cstart, cend = grams[gi]
            if overlaps(cstart, cend):
                continue
            # Same guard Pass 1 (merchant) already applies before checking
            # any embedding: a single-word generic/filler token carries no
            # category signal on its own, and short/generic words are
            # exactly the ones prone to a spurious embedding-proximity hit
            # (see the "kharcha" -> Utilities false positive above _FILLER's
            # definition). Multi-word grams are still checked -- this only
            # skips the risky single-word case, same scope as Pass 1's own
            # stopword gate.
            if len(_words) == 1 and (surface in _MERCHANT_STOPWORDS or surface in _FILLER):
                continue
            row = sims[gi]
            sem = row[semantic_cols]
            best_local = int(sem.argmax())
            best_idx = int(semantic_cols[best_local])
            best_score = float(sem[best_local])
            if best_score < L2_COSINE_FLOOR:
                continue
            best_value = _INDEX_ENTRIES[best_idx][2]
            rival = 0.0
            for ci in semantic_cols:
                if _INDEX_ENTRIES[int(ci)][2] != best_value:
                    rival = max(rival, float(row[int(ci)]))
            if best_score - rival < L2_MARGIN:
                continue
            field = _INDEX_ENTRIES[best_idx][1]
            if field == "decline_type" and intent != "decline":
                continue
            accepted.append((field, best_value, cstart, cend, best_score))
            consumed_spans.append((cstart, cend))

    # Multiple DISTINCT merchants ("swiggy and amazon") are represented by the
    # `merchants` list (companion to the scalar `merchant`), mirroring how
    # multi-category is handled — so a compound merchant inquiry resolves to
    # ALL of them in one query instead of collapsing to one / deferring to
    # Gemini (which would then keep only the first). A single merchant still
    # populates the scalar `merchant` so dispute/decline paths are untouched.
    merchant_values = {v for f, v, _, _, _ in accepted if f == "merchant"}
    multi_merchant = len(merchant_values) > 1

    out: dict = {}
    categories: list[str] = []
    merchants: list[str] = []
    field_confidence: dict[str, float] = {}

    def _record_conf(key: str, conf: float) -> None:
        # List-valued fields: the field only counts as confidently resolved
        # if every contributing item does, so keep the minimum.
        if key not in field_confidence or conf < field_confidence[key]:
            field_confidence[key] = conf

    # Apply in document order for stable category / merchant lists.
    for field, value, cstart, cend, conf in sorted(accepted, key=lambda a: a[2]):
        if field == "merchant":
            if multi_merchant:
                if value not in merchants:
                    merchants.append(value)
                _record_conf("merchants", conf)
            else:
                out.setdefault("merchant", value)
                _record_conf("merchant", conf)
        elif field == "category":
            if value not in categories:
                categories.append(value)
            _record_conf("category", conf)
        elif field not in out:  # decline_type / transaction_type: first wins
            out[field] = value
            _record_conf(field, conf)
        masked = _blank(masked, cstart, cend)
    if categories:
        out["category"] = categories
    if merchants:
        out["merchants"] = merchants

    return out, masked, field_confidence


# ---------------------------------------------------------------------------
# Multi-clause split (KI-2) — "swiggy from feb 2026 and amazon above 10000"
# ---------------------------------------------------------------------------
#
# Layer 1/2 above extract ONE global date/amount range and a `merchants` list
# from the whole query, which is correct only when a shared filter genuinely
# applies to every named merchant ("amazon and swiggy transactions above
# 1000"). It's WRONG when each merchant carries its own distinct scope
# ("swiggy from feb 2026 and amazon above 10000") — the flat merge silently
# applies both filters to both merchants. This step only fires when the
# whole-query pass already found 2+ distinct merchants (`merged["merchants"]`)
# AND per-segment re-extraction proves the segments carry DIFFERENT filter
# sets; if the segments agree (or none of them carry a filter at all), the
# existing flat `merchants` path is already correct and is left untouched —
# see KNOWN_ISSUES.md KI-2 and extractors.schema.FilterClause.

def _protected_and_spans(query: str) -> list[tuple[int, int]]:
    """Char spans of an 'and' that is the CONNECTOR inside a recognized
    amount-range ('between 2000 and 6000') or date-range ('between march
    and june') phrase -- these must never be treated as a clause separator."""
    spans = [(m.start(), m.end()) for m in _RANGE_AMT_RE.finditer(query)]
    spans += [(m.start(), m.end()) for m in _D_RANGE_RE.finditer(query)]
    return spans


def _split_top_level_separators(query: str) -> list[str]:
    """Split query into segments on every 'and' EXCEPT ones inside a
    protected range phrase. Each segment is expected to name at most one
    merchant, scoped to its own date/amount signal."""
    protected = _protected_and_spans(query)

    def _is_protected(pos: int) -> bool:
        return any(s <= pos < e for s, e in protected)

    bounds = [0]
    for m in re.finditer(r"\band\b|&|;|,(?!\d)", query, re.IGNORECASE):
        if _is_protected(m.start()):
            continue
        bounds.append(m.start())
        bounds.append(m.end())
    bounds.append(len(query))

    segments = []
    for i in range(0, len(bounds), 2):
        seg = query[bounds[i]:bounds[i + 1]].strip()
        if seg:
            segments.append(seg)
    return segments


def _segment_clause_signal(segment: str, intent: str, today: date) -> dict | None:
    """Re-run Layer 1 (date/amount) + Layer 2 (merchant only) scoped to ONE
    segment. Returns None if the segment doesn't cleanly name exactly one
    known merchant (multiple/zero merchants in one segment is too ambiguous
    to safely turn into a clause, so the caller aborts the whole split)."""
    amounts, masked = _extract_amounts(segment)
    dates, masked = _extract_dates(masked, today)
    l2_out, _, _ = _layer2(masked, intent)

    if l2_out.get("merchants") or not l2_out.get("merchant"):
        return None

    return {
        "merchant": l2_out["merchant"],
        "start_date": dates.get("start_date"),
        "end_date": dates.get("end_date"),
        "min_amount": amounts.get("min_amount"),
        "max_amount": amounts.get("max_amount"),
    }


def _try_clause_split(
    query: str, intent: str, today: date, whole_query_merchants: list[str],
) -> tuple[list[dict] | None, dict]:
    """Return (clauses, trace) where clauses is a list of clause dicts
    (merchant + its own date/amount scope) when the query cleanly segments
    into one clause per merchant AND those clauses carry genuinely different
    filters -- or None to keep the existing flat `merchants` behaviour
    unchanged. `trace` unconditionally records the segments, each segment's
    resolution, and which check passed/failed/short-circuited the attempt --
    consumed by trace_app.py's clause-split debug section (the model call
    never sees this; it's purely for a human debugging why a split did or
    didn't happen)."""
    segments = _split_top_level_separators(query)
    trace: dict = {"segments": segments, "checks": {}}

    if len(segments) < 2:
        trace["checks"]["min_two_segments"] = False
        trace["outcome"] = "flat"
        return None, trace
    trace["checks"]["min_two_segments"] = True

    resolved = [_segment_clause_signal(seg, intent, today) for seg in segments]
    trace["per_segment"] = [
        {"segment": seg, "resolved": r} for seg, r in zip(segments, resolved)
    ]
    if any(r is None for r in resolved):
        trace["checks"]["all_segments_resolve_one_merchant"] = False
        trace["outcome"] = "flat"
        return None, trace
    trace["checks"]["all_segments_resolve_one_merchant"] = True

    merchants = [r["merchant"] for r in resolved]
    if len(merchants) != len(set(merchants)):
        # same merchant named in 2+ segments -- not a clean split
        trace["checks"]["no_duplicate_merchants"] = False
        trace["outcome"] = "flat"
        return None, trace
    trace["checks"]["no_duplicate_merchants"] = True

    # Sanity check: the per-segment merchants must be exactly the same SET
    # the whole-query pass already found. If they disagree, the segmentation
    # is untrustworthy for this query -- fall back to the flat path rather
    # than risk silently dropping/inventing a merchant.
    trace["whole_query_merchants"] = whole_query_merchants

    def _brand_root(name: str) -> str:
        # Same brand can resolve to different canonical variants depending on
        # how much surrounding text the embedding match sees (e.g. "Amazon
        # India" vs "Amazon Pay" for the same word "amazon"). Compare by
        # first word only -- close enough to catch a GENUINE mismatch
        # (Swiggy vs Zomato) while not rejecting a same-brand variant
        # mismatch, which is a resolution-consistency artifact, not a real
        # ambiguity about which merchant the customer meant.
        return name.strip().lower().split()[0] if name.strip() else name

    segment_roots = {_brand_root(m) for m in merchants}
    whole_roots = {_brand_root(m) for m in whole_query_merchants}
    if segment_roots != whole_roots:
        trace["checks"]["matches_whole_query_merchant_set"] = False
        trace["outcome"] = "flat"
        return None, trace
    trace["checks"]["matches_whole_query_merchant_set"] = True

    filter_tuples = {
        (r["start_date"], r["end_date"], r["min_amount"], r["max_amount"])
        for r in resolved
    }
    if len(filter_tuples) <= 1:
        # Every segment carries the identical filter (including "no filter at
        # all") -- the flat `merchants` list already represents this exactly
        # right; don't regress the already-correct case (KI-2 point 2).
        trace["checks"]["filters_genuinely_differ"] = False
        trace["outcome"] = "flat"
        return None, trace
    trace["checks"]["filters_genuinely_differ"] = True

    if any(t == (None, None, None, None) for t in filter_tuples):
        # A completely bare segment ("amazon and swiggy transactions above
        # 1000" -> ["amazon", "swiggy transactions above 1000"]) is the
        # trailing-shared-filter idiom, not two independently-scoped
        # clauses -- "above 1000" reads as applying to both merchants, the
        # same as if it had been written "amazon and swiggy above 1000"
        # with no split at all. Only split when EVERY segment carries its
        # own distinguishing filter; otherwise defer to the flat path.
        trace["checks"]["no_bare_segment"] = False
        trace["outcome"] = "flat"
        return None, trace
    trace["checks"]["no_bare_segment"] = True

    trace["outcome"] = "clauses"
    return [
        {
            "merchant": r["merchant"],
            "start_date": r["start_date"],
            "end_date": r["end_date"],
            "min_amount": r["min_amount"],
            "max_amount": r["max_amount"],
        }
        for r in resolved
    ], trace


# ---------------------------------------------------------------------------
# Fallback decision
# ---------------------------------------------------------------------------

def _has_negation(query: str) -> bool:
    low = query.lower()
    if any(phrase in low for phrase in _NEGATION_PHRASES):
        return True
    words = set(re.split(r"[^a-z']+", low))
    if words & _NEGATION_TOKENS:
        return True
    return "n't" in low


def _anything_resolved(merged: dict) -> bool:
    return any(merged.get(k) is not None for k in (
        "start_date", "end_date", "merchant", "merchants", "category",
        "transaction_type", "decline_type", "min_amount", "max_amount",
        "clauses",
    ))


def _negation_relevant(merged: dict, intent: str) -> bool:
    """Negation only matters when we matched fields the intent actually uses."""
    if intent == "dispute":
        return merged.get("merchant") is not None or merged.get("merchants") is not None
    if intent == "decline":
        return any(merged.get(k) is not None for k in (
            "start_date", "end_date", "merchant", "merchants",
            "decline_type", "min_amount", "max_amount",
        ))
    return _anything_resolved(merged)


def _squash_contractions(text: str) -> str:
    """Collapse apostrophe contractions so residue tokenization doesn't leave
    orphan fragments like don + t from don't."""
    out = text.lower()
    for pattern, replacement in (
        (r"\bdon'?t\b", "dont"),
        (r"\bdidn'?t\b", "didnt"),
        (r"\bcan'?t\b", "cant"),
        (r"\bwon'?t\b", "wont"),
        (r"\bisn'?t\b", "isnt"),
        (r"\baren'?t\b", "arent"),
        (r"\bwasn'?t\b", "wasnt"),
        (r"\bweren'?t\b", "werent"),
        (r"\bhaven'?t\b", "havent"),
        (r"\bhasn'?t\b", "hasnt"),
        (r"\bhadn'?t\b", "hadnt"),
        (r"\bwouldn'?t\b", "wouldnt"),
        (r"\bcouldn'?t\b", "couldnt"),
        (r"\bshouldn'?t\b", "shouldnt"),
        (r"\bthere'?s\b", "theres"),
        (r"\bit'?s\b", "its"),
        (r"\bi'?m\b", "im"),
    ):
        out = re.sub(pattern, replacement, out)
    return out


def _residue_tokens(masked: str) -> list[str]:
    def _looks_like_filler_typo(token: str) -> bool:
        # Treat near-miss typos of common filler words ("wabnt" ~ "want") as
        # non-meaningful so they don't force unnecessary Gemini fallback.
        if token in _FILLER:
            return True
        if not token or len(token) < 4:
            return False
        for fill in _FILLER:
            if abs(len(token) - len(fill)) > 1:
                continue
            # substitution / insertion / deletion tolerance at one edit.
            if len(token) == len(fill):
                mismatches = sum(1 for a, b in zip(token, fill) if a != b)
                if mismatches <= 1:
                    return True
            elif len(token) + 1 == len(fill):
                for i in range(len(fill)):
                    if token == fill[:i] + fill[i + 1:]:
                        return True
            elif len(token) == len(fill) + 1:
                for i in range(len(token)):
                    if fill == token[:i] + token[i + 1:]:
                        return True
        return False

    return [
        t for t in re.split(r"[^a-z0-9+]+", _squash_contractions(masked))
        if t
        and t not in _NEGATION_TOKENS
        and not _looks_like_filler_typo(t)
        # A lone single letter is never a merchant/category/amount — it's
        # leftover noise like the "s" from a masked "year's". Drop it so it
        # doesn't force an unnecessary Gemini fallback.
        and not (len(t) == 1 and t.isalpha())
    ]


# A result-count limit ("last 3 declines", "5 results"). The trailing-count
# branch is bounded to 1-3 digits: a plausible limit is small, and this stops a
# 4-digit YEAR before a noun ("june 2025 transactions") being misread as a count.
_EXPLICIT_COUNT_RE = re.compile(
    r"\b(?:last|first|top|latest|recent)\s+\d{1,3}\b(?!\s*(?:days?|weeks?|months?|years?)\b)"
    r"|\b\d{1,3}\s+(?:transactions?|declines?|decline|payments?|results?|records?|entries|entry)\b",
    re.IGNORECASE,
)

# Single-token n-grams that must never resolve to a merchant — common English
# verbs/deictics that spuriously embed-close to merchant names ("make" -> MakeMyTrip).
_MERCHANT_STOPWORDS: frozenset[str] = frozenset({
    "make", "made", "charge", "one", "did", "don", "help", "tell", "give",
})


def _should_defer(
    masked: str, merged: dict, raw_query: str, intent: str, skip_negation: bool = False,
) -> tuple[bool, str]:
    """Decide whether to hand the query to Gemini instead of trusting the
    fast path. Returns (defer?, reason).

    skip_negation: set by _layered() on its SECOND call, after Layer 3 has
    already confirmed the negation was a well-typed exclusion (populated
    exclude_merchants/exclude_categories) -- re-checking negation here would
    trivially re-trigger on the same raw-query negation word regardless of
    what got resolved, so the caller explicitly vouches it's been handled.
    """
    tokens = [t for t in re.split(r"[^a-z0-9+]+", masked.lower()) if t]

    if any(t in _SUPERLATIVE_CUES for t in tokens) or "most recent" in masked.lower():
        return True, "superlative/ordinal implies limit logic"

    # Explicit numeric count ("last 3 declines", "show me 5 results"). Layer 1/2
    # don't own limit, and a Layer-2 semantic match can silently swallow the
    # "last N" span (e.g. "last 3 authz" -> decline_type=authentication),
    # dropping the count. Check the RAW query so a masked-away count still
    # forces the proven Gemini path, which extracts limit correctly.
    if _EXPLICIT_COUNT_RE.search(raw_query):
        return True, "explicit result count implies limit logic"

    if not skip_negation and _negation_relevant(merged, intent) and _has_negation(raw_query):
        if not (intent == "dispute" and _is_dispute_recognition_negation(raw_query)):
            return True, "negation could flip a matched entity"

    residue = _residue_tokens(masked)
    if residue:
        return True, f"unresolved tokens: {residue}"

    return False, "fully accounted for"


# ---------------------------------------------------------------------------
# Layer 3 -- local span extractor (Phase 5)
#
# CRITICAL CHANGE (per the long-horizon resolution-rate project): the old
# rule was "any unaccounted token -> defer to Gemini", a closed-world
# assumption that caps recall by construction -- Layer 1/2 can only ever
# recognize the exact regex/embedding patterns they were built for, so any
# genuinely novel phrasing of an otherwise-simple query was defering
# needlessly. Layer 3 only fires when Layer 1/2 left residue (never
# replaces them -- they still run first and still short-circuit everything
# else unchanged when they fully resolve a query). It proposes WHERE
# entities are; the SAME deterministic normalizers Layer 1/2 already use
# decide WHAT they mean, so raw model output can never become an
# unvalidated filter value. Confidence floor is a starting point (0.85),
# not yet calibrated against a dev-split risk-coverage sweep -- see the
# Phase 6 report for the honest, tuned number.
# ---------------------------------------------------------------------------

SPAN_CONFIDENCE_FLOOR = 0.75


def _resolve_span_to_field(span: dict, today: date) -> tuple[str, object] | None:
    """Map one span-extractor prediction to a validated (field, value) pair,
    or None if the deterministic normalizer can't make sense of it -- in
    which case the span is treated as if the model had never fired."""
    label, text = span["label"], span["text"]

    if label in ("MERCHANT", "EXCLUDE_MERCHANT"):
        canonical = resolve_merchant(text.strip())
        if canonical not in _KNOWN_MERCHANT_SET:
            return None
        return ("merchant" if label == "MERCHANT" else "exclude_merchants"), canonical

    if label == "DATE":
        parsed, _ = _extract_dates(text, today)
        if not parsed.get("start_date") or not parsed.get("end_date"):
            return None
        return "date_range", (parsed["start_date"], parsed["end_date"])

    if label == "AMOUNT":
        parsed, _ = _extract_amounts(text)
        if "min_amount" in parsed:
            return "min_amount", parsed["min_amount"]
        if "max_amount" in parsed:
            return "max_amount", parsed["max_amount"]
        return None

    if label in ("CATEGORY", "EXCLUDE_CATEGORY"):
        resolved = _normalize_categories([text])
        if not resolved:
            return None
        return ("category" if label == "CATEGORY" else "exclude_categories"), resolved

    if label == "DECLINE_TYPE":
        low = text.strip().lower()
        for phrase, canonical in _DECLINE_PHRASES.items():
            if phrase in low or low in phrase:
                return "decline_type", canonical
        return None

    return None


def _try_span_extractor_layer(
    raw_query: str, masked: str, merged: dict, today: date,
) -> tuple[dict, str, dict, dict] | None:
    """Only invoked when Layer 1/2 left residue. Runs the span extractor
    over the RAW query (it was trained on natural sentences, not
    partially-blanked ones), accepts only spans >= SPAN_CONFIDENCE_FLOOR,
    routes each through _resolve_span_to_field, and blanks accepted spans'
    source text out of `masked` (offsets are stable across both since
    _blank never shifts positions) so the residue check no longer flags
    them. Returns None if nothing new was resolved.

    The 4th return value (Phase 6) is field_confidence: dict[str, float],
    each accepted field name mapped to the span model's own confidence for
    the span that resolved it (list-valued fields take the min across
    contributing spans)."""
    spans = extract_spans(raw_query)
    if not spans:
        return None

    new_merged = dict(merged)
    new_masked = masked
    accepted, rejected = [], []
    has_negation_cue = _has_negation(raw_query)
    field_confidence: dict[str, float] = {}

    def _record_conf(key: str, conf: float) -> None:
        if key not in field_confidence or conf < field_confidence[key]:
            field_confidence[key] = conf

    for span in spans:
        # KI-3: the span model can mislabel a plain merchant/category mention
        # as EXCLUDE_MERCHANT/EXCLUDE_CATEGORY with no negation anywhere in
        # the query. Trusting that label unconditionally lets it wrongly
        # clear an already-correct inclusion field (e.g. "amazn" -> already-
        # resolved merchant='Amazon India' -> wiped to None). Require an
        # actual negation cue in the raw query before acting on an EXCLUDE_*
        # label at all; otherwise treat the span as the plain inclusion
        # label instead, so a genuine merchant/category mention still
        # resolves normally (and a value that's already correctly resolved
        # is simply left alone by the "already resolved" dedup below, rather
        # than destructively cleared).
        if span["label"] in ("EXCLUDE_MERCHANT", "EXCLUDE_CATEGORY") and not has_negation_cue:
            span = {
                **span,
                "label": "MERCHANT" if span["label"] == "EXCLUDE_MERCHANT" else "CATEGORY",
            }
        if span["confidence"] < SPAN_CONFIDENCE_FLOOR:
            rejected.append({**span, "why": "below confidence floor"})
            continue
        result = _resolve_span_to_field(span, today)
        if result is None:
            rejected.append({**span, "why": "normalizer rejected"})
            continue

        field, value = result
        if field == "date_range":
            if new_merged.get("start_date") or new_merged.get("end_date"):
                rejected.append({**span, "why": "date already resolved"})
                continue
            new_merged["start_date"], new_merged["end_date"] = value
            _record_conf("start_date", span["confidence"])
            _record_conf("end_date", span["confidence"])
        elif field in ("min_amount", "max_amount"):
            if new_merged.get(field) is not None:
                rejected.append({**span, "why": f"{field} already resolved"})
                continue
            new_merged[field] = value
            _record_conf(field, span["confidence"])
        elif field == "merchant":
            if new_merged.get("merchant"):
                rejected.append({**span, "why": "merchant already resolved"})
                continue
            new_merged["merchant"] = value
            _record_conf("merchant", span["confidence"])
        elif field in ("category", "exclude_merchants", "exclude_categories"):
            existing = new_merged.get(field) or []
            merged_list = list(existing)
            for v in (value if isinstance(value, list) else [value]):
                if v not in merged_list:
                    merged_list.append(v)
            new_merged[field] = merged_list
            _record_conf(field, span["confidence"])
            # A negated query ("not from amazon") is exactly the shape where
            # Layer 2's semantic match ran BEFORE the negation was known and
            # wrongly recorded the same merchant/category as an INCLUSION
            # (Bug found in Phase 5 integration testing: "show my spends not
            # from amazon" resolved with merchant='Amazon India' AND
            # exclude_merchants=['Amazon India'] simultaneously -- an
            # unsatisfiable AND'd SQL condition that would silently return
            # zero rows forever). Clear the contradicting inclusion field
            # for the exact value just excluded.
            if field == "exclude_merchants" and new_merged.get("merchant") in merged_list:
                new_merged["merchant"] = None
            if field == "exclude_merchants" and new_merged.get("merchants"):
                new_merged["merchants"] = [
                    m for m in new_merged["merchants"] if m not in merged_list
                ] or None
            if field == "exclude_categories" and new_merged.get("category"):
                new_merged["category"] = [
                    c for c in new_merged["category"] if c not in merged_list
                ] or None
        elif field == "decline_type":
            if new_merged.get("decline_type"):
                rejected.append({**span, "why": "decline_type already resolved"})
                continue
            new_merged["decline_type"] = value
            _record_conf("decline_type", span["confidence"])
        else:
            rejected.append({**span, "why": "unhandled field"})
            continue

        accepted.append(span)
        new_masked = _blank(new_masked, span["start"], span["end"])

    if not accepted:
        return None

    return new_merged, new_masked, {
        "accepted": [
            {"label": s["label"], "text": s["text"], "confidence": round(s["confidence"], 3)}
            for s in accepted
        ],
        "rejected": [
            {"label": s["label"], "text": s["text"], "why": s["why"]} for s in rejected
        ],
    }, field_confidence


# ---------------------------------------------------------------------------
# Phase 6 — per-field confidence floors (reused, not invented)
# ---------------------------------------------------------------------------

# Fields eligible for the narrow partial-Gemini-extraction path (nodes/
# parameter_node.py). Deliberately excludes clauses/sort_by/sort_order/limit
# -- those aren't tracked with a per-field confidence anywhere upstream, so
# there's nothing to reuse a floor from; scoping this to the fields Layer
# 1/2/3 actually attach a confidence to is the "don't over-engineer" cut.
PARTIAL_EXTRACTION_FIELDS: tuple[str, ...] = (
    "start_date", "end_date", "merchant", "merchants", "category",
    "transaction_type", "decline_type", "min_amount", "max_amount",
    "exclude_merchants", "exclude_categories",
)

# The floor a field's confidence must clear to count as "confidently
# resolved" for the missing-field check below. Each is the MINIMUM of the
# floors every mechanism that can populate that field already had to clear
# to write it at all (Layer 1 is always 1.0; Layer 2 merchant/category
# passes use L2_MERCHANT_FLOOR/L2_COSINE_FLOOR; Layer 3 spans use
# SPAN_CONFIDENCE_FLOOR; the Pass 1b RapidFuzz fallback uses
# L2_FUZZY_MERCHANT_FLOOR/100). Taking the minimum means a value that
# already cleared its OWN originating floor is never second-guessed here --
# this check exists to catch genuinely missing fields, not to re-litigate
# an acceptance decision Layer 1/2/3 already made.
_PARTIAL_FIELD_FLOOR: dict[str, float] = {
    "merchant": L2_MERCHANT_FLOOR,
    "merchants": L2_MERCHANT_FLOOR,
    "category": L2_COSINE_FLOOR,
    "decline_type": L2_COSINE_FLOOR,
    "exclude_merchants": SPAN_CONFIDENCE_FLOOR,
    "exclude_categories": SPAN_CONFIDENCE_FLOOR,
    "transaction_type": 1.0,
    "start_date": SPAN_CONFIDENCE_FLOOR,
    "end_date": SPAN_CONFIDENCE_FLOOR,
    "min_amount": SPAN_CONFIDENCE_FLOOR,
    "max_amount": SPAN_CONFIDENCE_FLOOR,
}


def missing_or_low_confidence_fields(
    merged: dict, field_confidence: dict, intent: str,
) -> list[str]:
    """Phase 6: which of PARTIAL_EXTRACTION_FIELDS are either absent from
    `merged` or present with a confidence below that field's floor. Used to
    decide whether a defer can be narrowed to just these fields instead of a
    full re-extraction. decline_type is only ever relevant for the decline
    intent -- mirrors the same intent gate used everywhere else in this
    module, so an inquire/dispute query is never asked to "fill in" a field
    that's meaningless for it."""
    missing: list[str] = []
    for field in PARTIAL_EXTRACTION_FIELDS:
        if field == "decline_type" and intent != "decline":
            continue
        value = merged.get(field)
        if not value:
            missing.append(field)
            continue
        conf = field_confidence.get(field, 0.0)
        if conf < _PARTIAL_FIELD_FLOOR.get(field, 1.0):
            missing.append(field)
    return missing


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def _layered(query: str, intent: str) -> tuple[TransactionFilters | None, dict]:
    """Core fast path. Returns (filters, trace). filters is None when the
    caller should defer to the Gemini extractor. The trace is for tests /
    observability and names which layer resolved what."""
    today = date.today()
    trace: dict = {"layer1": {}, "layer2": {}, "decision": None, "reason": None}

    masked = query

    # ── Layer 1 (own failure boundary) ────────────────────────────────────
    l1: dict = {}
    try:
        l1, masked = _layer1(masked, today)
    except Exception:
        log.exception("fast-path Layer 1 failed; continuing without it")
        l1, masked = {}, query
    trace["layer1"] = dict(l1)
    # Captured for _extract_superlative_limit's fallback check below: this is
    # the ONLY point where "was this cue consumed as part of a date phrase"
    # is knowable (Layer 1 owns date-phrase masking). Layer 2 can separately
    # also consume a superlative word as part of a wider merchant/category
    # n-gram match ("latest paytm payment" matching "latest paytm" as one
    # span) -- that's a DIFFERENT kind of consumption than a date phrase, and
    # shouldn't hide a genuine ordinal-as-limit cue from the superlative rule.
    masked_after_l1 = masked

    # ── Layer 2 (own failure boundary) ────────────────────────────────────
    l2: dict = {}
    try:
        l2, masked, l2_conf = _layer2(masked, intent)
    except Exception:
        log.exception("fast-path Layer 2 failed; continuing without it")
        l2, l2_conf = {}, {}
        # masked intentionally left as whatever Layer 1 produced
    trace["layer2"] = dict(l2)

    # Merge; Layer 1 wins the only overlapping key (transaction_type), since
    # its exact keyword match is more precise than a semantic phrase hit.
    merged: dict = {**l2, **l1}

    # Phase 6: per-field confidence, mirroring the same merge precedence as
    # `merged` above (Layer 1 wins transaction_type). Layer 1 is
    # deterministic regex/keyword matching -- no natural probability, so a
    # match is treated as certain (1.0), same convention as an exact string
    # match anywhere else in this module.
    field_confidence: dict[str, float] = {**l2_conf, **{k: 1.0 for k in l1}}

    # ── Multi-clause split (KI-2, own failure boundary) ───────────────────
    # Only attempted when the whole-query pass already found 2+ distinct
    # merchants; see _try_clause_split's docstring for when it actually
    # switches to `clauses` vs. leaving the flat `merchants` path untouched.
    if intent == "inquire" and len(merged.get("merchants") or []) >= 2:
        try:
            clauses, clause_split_trace = _try_clause_split(
                query, intent, today, merged["merchants"]
            )
        except Exception:
            log.exception("fast-path clause split failed; continuing without it")
            clauses, clause_split_trace = None, {
                "segments": [], "checks": {}, "outcome": "flat",
                "error": "exception during split (see logs)",
            }
        trace["clause_split"] = clause_split_trace
        if clauses is not None:
            trace["clauses"] = clauses
            for key in ("merchant", "merchants", "start_date", "end_date",
                        "min_amount", "max_amount"):
                merged.pop(key, None)
                field_confidence.pop(key, None)
            merged["clauses"] = clauses
            for clause in clauses:
                if clause.get("merchant"):
                    masked = re.sub(
                        re.escape(clause["merchant"]), " ", masked, flags=re.IGNORECASE
                    )
            masked = re.sub(r"\b\d[\d,]*\b", " ", masked)

    # Fix 3 rule additions (KI-14 follow-up) -- both run BEFORE _should_defer
    # so a query they fully resolve never trips its superlative/negation
    # defer checks in the first place, the same way Layer 1's date-phrase
    # masking already keeps "last month" from tripping the superlative
    # check. Both are pure regex/control-flow, not new classification: the
    # superlative rule encodes prompts/parameter_extraction_prompt.txt's own
    # documented "Ordinal-as-limit" transformation deterministically instead
    # of deferring just to have the model apply the identical rule; the
    # decline_type flip exploits VALID_DECLINE_TYPES being a closed 2-value
    # enum, where "not X" is unambiguous by construction.
    superlative_fields, masked = _extract_superlative_limit(masked, query)
    if not superlative_fields:
        # Fallback: Layer 2 may have already consumed the cue as part of a
        # wider phrase match (see masked_after_l1's comment above). Re-check
        # against the pre-Layer-2 text purely to recover the signal -- if
        # Layer 2 ate it, it's already gone from the CURRENT `masked`, so
        # there's nothing left to blank there.
        superlative_fields, _ = _extract_superlative_limit(masked_after_l1, query)
    if superlative_fields:
        merged.update(superlative_fields)
        field_confidence.update({k: 1.0 for k in superlative_fields})
        trace["superlative_limit"] = superlative_fields

    # _should_defer's own negation check re-scans the RAW query for negation
    # cues regardless of what's already been resolved (that's the whole
    # point of its skip_negation param, normally set by the Layer-3 EXCLUDE_*
    # path below) -- without skip_negation=True here, a successful flip would
    # immediately get re-deferred by the exact negation cue it just resolved.
    # Safe specifically because the flip's own guard already requires
    # decline_type to be the ONLY negatable field (merchant/merchants/min_
    # amount/max_amount all absent), so there is nothing else left for
    # negation to be relevant to.
    decline_type_flipped = _try_decline_type_negation_flip(query, merged, intent)
    if decline_type_flipped:
        field_confidence["decline_type"] = 1.0
        trace["decline_type_negation_flip"] = merged["decline_type"]

    defer, reason = _should_defer(masked, merged, query, intent, skip_negation=decline_type_flipped)
    trace["reason"] = reason

    # ── Layer 3 (own failure boundary): only when Layer 1/2 left residue OR
    # deferred purely on negation. Never runs otherwise -- a query Layer 1/2
    # already fully resolves is unaffected by Phase 5, same speed/behavior
    # as before.
    is_residue_defer = defer and reason.startswith("unresolved tokens")
    is_negation_defer = defer and reason == "negation could flip a matched entity"
    if is_residue_defer or is_negation_defer:
        try:
            l3_result = _try_span_extractor_layer(query, masked, merged, today)
        except Exception:
            log.exception("fast-path Layer 3 (span extractor) failed; continuing without it")
            l3_result = None

        if l3_result is not None:
            new_merged, new_masked, l3_trace, l3_conf = l3_result
            trace["layer3"] = l3_trace

            if is_negation_defer:
                # Only accept if Layer 3 resolved this specifically via an
                # EXCLUDE_* span -- confirms the negation was a well-typed
                # exclusion ("not from amazon"), not an ambiguous
                # entity-flip correction ("it wasn't amazon, it was X"),
                # which must keep deferring exactly as before.
                has_exclude = any(
                    a["label"] in ("EXCLUDE_MERCHANT", "EXCLUDE_CATEGORY")
                    for a in l3_trace["accepted"]
                )
                if has_exclude:
                    merged, masked = new_merged, new_masked
                    field_confidence.update(l3_conf)
                    defer, reason = _should_defer(masked, merged, query, intent, skip_negation=True)
                    trace["reason"] = reason
                # else: keep the original negation-defer verdict untouched.

            else:
                merged, masked = new_merged, new_masked
                field_confidence.update(l3_conf)
                defer, reason = _should_defer(masked, merged, query, intent)
                trace["reason"] = reason
        else:
            trace["layer3"] = {"accepted": [], "rejected": []}

    # Phase 6: expose the partial state regardless of outcome, so a caller
    # that gets back (None, trace) on defer can still attempt a NARROWER
    # Gemini call for just the missing/low-confidence fields instead of a
    # full re-extraction. Harmless additive keys for every existing
    # trace-reading caller (tests, trace_runner, streamlit_trace_app).
    trace["merged"] = dict(merged)
    trace["field_confidence"] = dict(field_confidence)

    if defer:
        trace["decision"] = "gemini"
        return None, trace

    # Build the response dict the Gemini path would have produced, then run
    # the SAME normalization + validation so behaviour is identical.
    response = {
        "start_date": merged.get("start_date"),
        "end_date": merged.get("end_date"),
        "merchant": merged.get("merchant"),
        "merchants": merged.get("merchants"),
        "category": merged.get("category"),
        "transaction_type": merged.get("transaction_type"),
        "decline_type": merged.get("decline_type") if intent == "decline" else None,
        "min_amount": merged.get("min_amount"),
        "max_amount": merged.get("max_amount"),
        "exclude_merchants": merged.get("exclude_merchants"),
        "exclude_categories": merged.get("exclude_categories"),
        "clauses": merged.get("clauses"),
        "sort_by": "transaction_date",
        # Fix 3: previously hardcoded -- limit/sort_order were never
        # resolvable by the fast path at all (see _extract_superlative_limit
        # below), so a query that reached this point could only ever get the
        # bare defaults. Now reflects whatever _extract_superlative_limit
        # resolved, defaulting to the same DESC/None as before when it found
        # nothing.
        "sort_order": merged.get("sort_order", "DESC"),
        "limit": merged.get("limit"),
    }

    try:
        response = normalize_response(response)
        filters = validate_response(response)
    except Exception:
        # ToolValidationError propagates (same as the Gemini path); any other
        # unexpected failure degrades to Gemini rather than breaking the turn.
        from errors.exceptions import ToolValidationError
        import sys
        exc = sys.exc_info()[1]
        if isinstance(exc, ToolValidationError):
            raise
        log.exception("fast-path assembly failed; deferring to Gemini")
        trace["decision"] = "gemini"
        trace["reason"] = "assembly error"
        return None, trace

    trace["decision"] = "fast"
    return filters, trace


def run_layered_extraction(query: str, intent: str) -> TransactionFilters | None:
    """Public entry. Returns a TransactionFilters when the fast path fully
    handled the query, or None when the caller should fall back to the
    existing Gemini extractor."""
    filters, _ = _layered(query, intent)
    return filters


def run_layered_extraction_traced(
    query: str, intent: str
) -> tuple[TransactionFilters | None, dict]:
    """Same as run_layered_extraction but also returns the trace. Used by the
    test harness to report which layer resolved each query."""
    return _layered(query, intent)
