"""
transaction_selector.py
-----------------------
Resolves which transaction from last_transaction_results the customer
is referring to, and writes it to selected_transaction in ADK state.

Resolution priority:
  1. Single record in list → auto-select.
  2. Ordinal/positional: first/1st/second/2nd/third/3rd/fourth/fifth/last/latest
     Also handles "2nd last", "second last", "third from last".
  3. Amount: exact match ±₹0.01.
  4. Date extracted from within the query (handles both day-first "31st may"
     and month-first "nov 6th"). Multiple matches on the same date are
     tie-broken by merchant score using additional query words. If scores
     are tied, writes candidate_transactions so the pipeline can ask the
     customer to narrow rather than guessing.
  5. Merchant bidirectional substring match. Includes short but meaningful
     merchant keywords (pay, jio, ola, kfc, sbi) that a len>3 filter misses.

Sets:
  tool_context.state["selected_transaction"]   — single resolved record
  tool_context.state["candidate_transactions"] — list when date-tied and no
                                                 merchant signal to break tie

Never raises. Does nothing when no transactions are in state or no signal.
"""

import re
from datetime import datetime

from google.adk.tools import ToolContext


# ---------------------------------------------------------------------------
# Ordinal vocabulary
# ---------------------------------------------------------------------------

# Forward ordinals: word → zero-based index into transactions list
_ORDINAL_FORWARD: dict[str, int] = {
    "first": 0,  "1st": 0,
    "second": 1, "2nd": 1,
    "third": 2,  "3rd": 2,
    "fourth": 3, "4th": 3,
    "fifth": 4,  "5th": 4,
    "sixth": 5,  "6th": 5,
    "seventh": 6,"7th": 6,
    "eighth": 7, "8th": 7,
    "ninth": 8,  "9th": 8,
    "tenth": 9,  "10th": 9,
    "latest": 0,
}

# "last", "2nd last", "second from last", "third last", …
# Pattern: optional-ordinal + optional-"from" + "last"
_REVERSE_PATTERN = re.compile(
    r"\b(first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th)"
    r"(?:\s+from)?\s+(?:the\s+)?last\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Merchant helpers
# ---------------------------------------------------------------------------

_STOPWORDS: frozenset[str] = frozenset({
    "the", "a", "an", "this", "that", "these", "those",
    "my", "your", "our", "its", "is", "was", "are", "were",
    "one", "from", "for", "with", "about", "and", "or", "not",
    "show", "what", "why", "when", "how", "which", "did", "do",
    "dont", "doesnt", "didnt", "wont", "cant",
    "recognize", "recognise", "transaction", "payment", "charge",
    "purchase", "order", "last", "first", "second", "third",
    "fourth", "fifth", "latest",
})

# Short merchant keywords that matter but are ≤3 chars (bypassed by len>3).
_SHORT_MERCHANT_KEYS: frozenset[str] = frozenset({
    "pay", "jio", "ola", "kfc", "sbi", "hdfc", "ubi",
    "big", "bms", "irb", 
})


def _merchant_name(txn: dict) -> str:
    return (
        txn.get("transaction_description")
        or txn.get("merchant")
        or ""
    ).lower().strip()


def _query_words(query_lower: str) -> frozenset[str]:
    """All meaningful words: len>3 non-stopwords OR known short merchant keys."""
    return frozenset(
        w
        for w in re.split(r"\W+", query_lower)
        if (len(w) > 3 and w not in _STOPWORDS) or w in _SHORT_MERCHANT_KEYS
    )


def _merchant_score(query_lower: str, qwords: frozenset[str], txn: dict) -> int:
    """
    Bidirectional overlap score between a transaction's merchant name and the
    query. Returns 0 when there is no signal. Higher is better.
    """
    name = _merchant_name(txn)
    if not name:
        return 0

    name_words = frozenset(
        w
        for w in re.split(r"\W+", name)
        if (len(w) > 3 and w not in _STOPWORDS) or w in _SHORT_MERCHANT_KEYS
    )

    # Also include short merchant keys that appear in the query string
    extended_qwords = qwords | frozenset(
        w for w in re.split(r"\W+", query_lower)
        if w in _SHORT_MERCHANT_KEYS
    )

    forward  = sum(1 for qw in extended_qwords if qw in name)   # query→merchant
    backward = sum(1 for nw in name_words     if nw in query_lower)  # merchant→query
    return forward + backward


def _scope_to_named_merchant(
    query_lower: str, qwords: frozenset[str], transactions: list[dict]
) -> list[dict]:
    """If the query names a merchant that only some of the currently-loaded
    transactions belong to, narrow to that merchant's subset BEFORE ordinal
    resolution runs — so "the zepto one, the second charge" resolves the
    2nd Zepto transaction, not the 2nd transaction overall (which could be
    a different merchant entirely when the loaded list mixes merchants,
    e.g. after "show my zepto and blinkit spends").

    Returns the original list unchanged when the query has no merchant
    signal, or when that signal doesn't isolate a proper non-empty subset
    (0 matches, or every record matches) — an ordinal with no merchant
    qualifier, or a list that's already single-merchant, must keep
    resolving against the full list exactly as before.
    """
    scored = [(txn, _merchant_score(query_lower, qwords, txn)) for txn in transactions]
    matched = [txn for txn, score in scored if score > 0]
    if 0 < len(matched) < len(transactions):
        return matched
    return transactions


# ---------------------------------------------------------------------------
# Date extraction
# ---------------------------------------------------------------------------

_MONTH_RE = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?)"
)

# Day-first: "31 may", "31st may", "14 jun 2026"
_PAT_DAY_FIRST = re.compile(
    rf"\b(\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH_RE}(?:\s+\d{{4}})?)\b",
    re.IGNORECASE,
)
# Month-first: "nov 6th", "november 6", "may 31"
_PAT_MONTH_FIRST = re.compile(
    rf"\b({_MONTH_RE}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:\s+\d{{4}})?)\b",
    re.IGNORECASE,
)

# Bare month + year, no day at all ("dec 2025", "december 2025") — used
# ONLY for the dispute DB-fallback's wider merchant+month search, NOT for
# the day-level candidate matching in section 5 below (which needs an
# exact day to compare against currently-shown candidates).
_PAT_MONTH_YEAR_ONLY = re.compile(
    rf"\b({_MONTH_RE}\s+(?:19|20)\d\d)\b",
    re.IGNORECASE,
)

_MONTH_NUM: dict[str, int] = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}

_FMTS_DAY_FIRST   = ["%d %b", "%d %B", "%d %b %Y", "%d %B %Y"]
_FMTS_MONTH_FIRST = ["%b %d", "%B %d", "%b %d %Y", "%B %d %Y"]


def _extract_date(query: str) -> datetime | None:
    """
    Extract and parse a date FRAGMENT from anywhere inside a natural query.
    Returns datetime (year=1900 when no year given) or None.
    """
    q = query.lower()
    for pat, fmts in (
        (_PAT_DAY_FIRST,   _FMTS_DAY_FIRST),
        (_PAT_MONTH_FIRST, _FMTS_MONTH_FIRST),
    ):
        m = pat.search(q)
        if not m:
            continue
        fragment = re.sub(r"(\d+)(?:st|nd|rd|th)", r"\1", m.group(1).strip())
        for fmt in fmts:
            try:
                return datetime.strptime(fragment, fmt)
            except ValueError:
                pass
    return None


def _txn_date(txn: dict) -> datetime | None:
    raw = str(txn.get("transaction_date", ""))
    try:
        return datetime.strptime(raw, "%Y-%m-%d")
    except (ValueError, TypeError):
        return None


def _dates_match(parsed: datetime, txn_dt: datetime) -> bool:
    if parsed.year == 1900:
        return parsed.month == txn_dt.month and parsed.day == txn_dt.day
    return parsed.date() == txn_dt.date()


def extract_date_signal(query: str) -> datetime | None:
    """
    Public wrapper around the internal date-fragment extractor, for use
    outside the selector — e.g. agents/pipeline.py falls back to querying
    the DB directly when the customer's date ("27th june") isn't present in
    the currently-loaded last_transaction_results (Bug 4).
    """
    return _extract_date(query)


def extract_month_signal(query: str) -> tuple[int, int] | None:
    """
    Extract a bare month+year (no day) from the query, e.g. "dec 2025" ->
    (2025, 12). Returns None if no such bare month+year fragment is
    present. Separate from extract_date_signal on purpose — that function
    is used for exact-day matching against currently-shown candidates
    (transaction_selector section 5), which a month-only signal cannot
    participate in. Used both by pipeline.py's wider merchant+month DB
    fallback search and by transaction_selector's own multi-signal guard
    below.
    """
    m = _PAT_MONTH_YEAR_ONLY.search(query.lower())
    if not m:
        return None
    parts = m.group(1).split()
    month_word, year_word = parts[0], parts[1]
    try:
        return int(year_word), _MONTH_NUM[month_word[:3]]
    except (KeyError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Amount extraction
# ---------------------------------------------------------------------------

# Negative lookahead rejects a number immediately followed by an ordinal
# suffix ("3rd", "2nd") -- that's section 2/3's ordinal vocabulary, not an
# amount. Without this, "the 3rd one is not mine" parses as amount=3.0 (the
# digit off "3rd") -- harmless for the old section-4-only amount match (no
# transaction is ever within band of ₹3, so it just silently found nothing
# and fell through), but the multi-signal guard below treats any amount
# signal as a hard requirement, so this false positive wrongly rejected a
# pure ordinal reference against a list that never had ordinals to spare.
_AMOUNT_RE = re.compile(r"₹?\s*([\d,]+(?:\.\d+)?)(?!\s*(?:st|nd|rd|th)\b)", re.IGNORECASE)


def _extract_amount(query: str) -> float | None:
    """Extract a plausible rupee amount mentioned anywhere in the query
    (e.g. "around 2500 rupees" -> 2500.0). Returns None when no positive
    numeric amount is present. Shared by section 4's fuzzy amount match and
    the multi-signal guard below, so both parse the query exactly the same
    way.

    Date/month fragments are stripped first -- otherwise the bare year in
    "aug 2026" or "31 may 2026" gets misread as a rupee amount (e.g. 2026.0),
    which used to be harmless (section 4 only acts on an actual band match)
    but would wrongly fail the multi-signal guard below: a query whose ONLY
    real signal is a month/date would spuriously also require the record's
    amount to be ~2026, rejecting an otherwise-correct candidate.
    """
    stripped = query
    for pat in (_PAT_DAY_FIRST, _PAT_MONTH_FIRST, _PAT_MONTH_YEAR_ONLY):
        stripped = pat.sub(" ", stripped)
    m = _AMOUNT_RE.search(stripped)
    if not m:
        return None
    try:
        value = float(m.group(1).replace(",", ""))
    except ValueError:
        return None
    return value if value > 0 else None


# ---------------------------------------------------------------------------
# Multi-signal consistency check
# ---------------------------------------------------------------------------


def _merchant_signal_from_qwords(
    query_lower: str, qwords: frozenset[str], transactions: list[dict]
) -> frozenset[str] | None:
    """Decide whether `qwords` actually asserts a merchant filter, using the
    SAME discriminates-a-proper-subset test _scope_to_named_merchant already
    uses for ordinal scoping (score>0 for SOME but not ALL loaded records).

    qwords is a loose "length>3, non-stopword" bag, not a verified merchant
    name -- plenty of ordinary words end up in it that were never meant as a
    merchant filter ("looks", "right" in a confirmation reply; a bare amount
    like "1200" or the word "rupee" in an amount-only query). Treating ANY
    non-empty qwords as an asserted filter (score>0 required from every
    candidate) made those turn into spurious rejections against every
    candidate, since none of "looks"/"right"/"1200"/"rupee" ever appears in a
    merchant description. Requiring it to discriminate a proper subset of
    the CURRENTLY loaded records -- matches some, but not all or none -- is
    the same bar _scope_to_named_merchant already applies, and rules out
    those false positives: a real merchant mention among a mixed-merchant
    list narrows to a strict subset; incidental words either match nothing
    (already handled correctly by section 6 falling through) or, when every
    record happens to share the mentioned word (e.g. "amazon" against two
    Amazon variants), narrowing would be a no-op anyway.
    """
    if not qwords:
        return None
    matched = [t for t in transactions if _merchant_score(query_lower, qwords, t) > 0]
    if 0 < len(matched) < len(transactions):
        return qwords
    return None


def _candidate_satisfies_signals(
    txn: dict,
    day_signal: datetime | None,
    month_signal: tuple[int, int] | None,
    amount_signal: float | None,
    merchant_signal: frozenset[str] | None,
    query_lower: str,
) -> bool:
    """True iff `txn` is consistent with EVERY filter signal actually present
    in the query. A signal that's None was never asked for (or, for
    merchant, didn't clearly discriminate among what's loaded -- see
    _merchant_signal_from_qwords), so it's trivially satisfied — this only
    rules a candidate OUT when the query named something specific (a date, a
    month, an amount, a merchant) that this particular record contradicts."""
    if day_signal is not None:
        dt = _txn_date(txn)
        if not (dt and _dates_match(day_signal, dt)):
            return False
    if month_signal is not None:
        dt = _txn_date(txn)
        if not (dt and (dt.year, dt.month) == month_signal):
            return False
    if amount_signal is not None:
        try:
            txn_amt = float(txn.get("amount", -9999))
        except (ValueError, TypeError):
            return False
        tolerance = max(amount_signal * 0.10, 50.0)
        if abs(txn_amt - amount_signal) > tolerance:
            return False
    if merchant_signal and _merchant_score(query_lower, merchant_signal, txn) <= 0:
        return False
    return True


# ---------------------------------------------------------------------------
# Main selector
# ---------------------------------------------------------------------------

def transaction_selector(query: str, tool_context: ToolContext) -> None:
    """
    Resolve which transaction the customer is referring to and write it to
    tool_context.state["selected_transaction"].

    May also write tool_context.state["candidate_transactions"] when a date
    matches multiple records and merchant scoring cannot break the tie — the
    pipeline will then ask the customer to narrow.

    Never raises, never modifies state when no signal found.
    """
    transactions: list[dict] = tool_context.state.get(
        "last_transaction_results", []
    )
    if not transactions:
        return

    # Record HOW this turn resolved a transaction, so callers can tell a
    # genuine single-record narrowing (single/ordinal/amount/date) apart from a
    # merchant-substring match that merely picked the best of MANY same-merchant
    # records. Decline detail mode (agents/pipeline.py) relies on this: full
    # reason/recommendation must only render once one specific decline is
    # identified, never for every Swiggy decline just because "swiggy" appeared
    # in the query. Reset each turn; set at the point of resolution below.
    tool_context.state["selection_method"] = None

    query_lower = query.lower()
    qwords = _query_words(query_lower)
    day_signal = _extract_date(query)
    month_signal = extract_month_signal(query)
    amount_signal = _extract_amount(query)

    # ── 0. Multi-filter consistency guard ───────────────────────────────────
    # A query can name several filters at once (merchant + month, merchant +
    # exact date, amount + date, ...). Each section below (1/4/5/6) resolves
    # against ONE filter type and has no visibility into whether a candidate
    # it likes also satisfies the OTHER filters the customer named this turn
    # — e.g. section 6's merchant match would happily re-select a stale
    # last_transaction_results record just because the merchant matches,
    # even though the customer also said "dec 2025" and that record is from
    # August. If NOTHING currently loaded satisfies every signal actually
    # present in the query, bail out here (leave selected_transaction unset)
    # instead of letting a later section silently ignore whichever filter it
    # doesn't check. agents/pipeline.py's DB fallback re-derives these same
    # signals from the query text and searches full history — it picks up
    # from here whenever selected_transaction is left unset.
    merchant_signal = _merchant_signal_from_qwords(query_lower, qwords, transactions)
    any_signal = (
        day_signal is not None
        or month_signal is not None
        or amount_signal is not None
        or merchant_signal is not None
    )
    if any_signal and not any(
        _candidate_satisfies_signals(
            t, day_signal, month_signal, amount_signal, merchant_signal, query_lower
        )
        for t in transactions
    ):
        return

    # ── 1. Single record: auto-select ─────────────────────────────────────────
    if len(transactions) == 1:
        tool_context.state["selected_transaction"] = transactions[0]
        tool_context.state["selection_method"] = "single"
        return

    # Ordinals ("the first one", "the second charge") must resolve WITHIN
    # a named merchant when the query also names one, not across the whole
    # mixed list — see _scope_to_named_merchant. Computed once, used by
    # both ordinal steps below; every other step keeps using the full,
    # unscoped `transactions` list (amount/date matching already have their
    # own correct semantics and must not be narrowed by this).
    ordinal_scope = _scope_to_named_merchant(query_lower, qwords, transactions)

    # ── 2. Reverse ordinals: "last", "2nd last", "third from last" ───────────
    # Check "plain last" (not preceded by another ordinal)
    if re.search(r"\blast\b", query_lower) and not _REVERSE_PATTERN.search(query_lower):
        tool_context.state["selected_transaction"] = ordinal_scope[-1]
        tool_context.state["selection_method"] = "ordinal"
        return

    rev_m = _REVERSE_PATTERN.search(query_lower)
    if rev_m:
        word = rev_m.group(1).lower()
        offset = _ORDINAL_FORWARD.get(word, 0) + 1  # 1=last, 2=2nd-last, …
        if offset <= len(ordinal_scope):
            tool_context.state["selected_transaction"] = ordinal_scope[-offset]
            tool_context.state["selection_method"] = "ordinal"
        return

    # ── 3. Forward ordinals: "first", "2nd", "third", … ─────────────────────
    # Tokenise so "3rd" in "3rd party" doesn't accidentally match
    tokens = set(re.split(r"\W+", query_lower))
    for word, idx in _ORDINAL_FORWARD.items():
        if word in tokens and word not in ("last", "latest"):
            if idx < len(ordinal_scope):
                tool_context.state["selected_transaction"] = ordinal_scope[idx]
                tool_context.state["selection_method"] = "ordinal"
            return

    # ── 4. Amount match (fuzzy ±10% band) ─────────────────────────────────────
    # Humans round when recalling amounts. "25000" should match ₹24,846.71.
    # "7000" should match ₹6,974.41. Use a ±10% tolerance band and pick the
    # transaction with the smallest absolute difference within that band.
    # Exact match (±₹0.01) is effectively covered since it's well within 10%.
    if amount_signal is not None:
        tolerance = max(amount_signal * 0.10, 50.0)  # 10% or ₹50 minimum band
        band_hits = []
        for txn in transactions:
            try:
                txn_amt = float(txn.get("amount", -9999))
                diff = abs(txn_amt - amount_signal)
                if diff <= tolerance:
                    band_hits.append((diff, txn))
            except (ValueError, TypeError):
                pass
        if band_hits:
            # Pick the closest match
            band_hits.sort(key=lambda x: x[0])
            tool_context.state["selected_transaction"] = band_hits[0][1]
            tool_context.state["selection_method"] = "amount"
            return

    # ── 5. Date extraction with merchant tie-breaking ─────────────────────────
    parsed = day_signal
    if parsed is not None:
        hits: list[dict] = []
        for txn in transactions:
            dt = _txn_date(txn)
            if dt and _dates_match(parsed, dt):
                hits.append(txn)

        if len(hits) == 1:
            tool_context.state["selected_transaction"] = hits[0]
            tool_context.state["selection_method"] = "date"
            return

        if len(hits) > 1:
            scored = [(txn, _merchant_score(query_lower, qwords, txn)) for txn in hits]
            best_score = max(s for _, s in scored)
            if best_score > 0:
                # Pick highest-scored; ties → first (most recent, list is DESC).
                # date + merchant together still identify one specific record.
                winner = max(scored, key=lambda x: x[1])
                tool_context.state["selected_transaction"] = winner[0]
                tool_context.state["selection_method"] = "date"
                return
            # Tied at 0 — no merchant signal in query. Surface candidates.
            tool_context.state["candidate_transactions"] = hits
            return

    # ── 6. Merchant bidirectional substring match ──────────────────────────────
    # NOTE: this can pick a single "best" record even when MANY records share
    # the matched merchant (e.g. 26 Swiggy declines). Callers that need a
    # genuine single-record narrowing must check selection_method == "merchant"
    # and confirm uniqueness themselves — see the decline detail-mode gate.
    best_match: dict | None = None
    best_score = 0

    for txn in transactions:
        sc = _merchant_score(query_lower, qwords, txn)
        if sc > best_score:
            best_score = sc
            best_match = txn

    if best_match is not None and best_score > 0:
        tool_context.state["selected_transaction"] = best_match
        tool_context.state["selection_method"] = "merchant"
