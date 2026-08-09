import json
import logging
import os
import re
from google import genai
from config.settings import GEMINI_API_KEY
from extractors.schema import TransactionFilters, FilterClause
from extractors.merchant_resolver import resolve_merchant, KNOWN_MERCHANTS
from pathlib import Path
from datetime import date
from datetime import datetime
from pydantic import BaseModel
from errors.exceptions import ToolValidationError
from cache.redis_cache import get_params, set_params

log = logging.getLogger(__name__)

client = genai.Client(
    api_key=GEMINI_API_KEY,
)

# --- LLM backend selection for parameter extraction ---------------------
# Reads the SAME MODEL_BACKEND env var agents/agent.py's tool-selection
# model uses -- deliberately not a second switch. Gemini's response_schema=
# structured-output feature has no Sarvam/Qwen equivalent, so those paths
# ask for raw JSON via prompt instruction and parse it the same way the
# fast path's own assembled dicts already are (normalize_response/
# validate_response don't care which model produced the dict).
#
# In practice MODEL_BACKEND=qwen never reaches this function at all --
# nodes/parameter_node.py branches away before calling extract_parameters/
# extract_missing_parameters for that backend (Qwen's architecture is a
# single merged extraction+tool-selection call; see that module's
# _partial_filters_from_merged docstring). The "qwen" branch below exists
# so this module is still correct on its own if ever called directly
# (e.g. a script or test that imports extract_parameters without going
# through the pipeline).
_SARVAM_MODEL = os.getenv("SARVAM_MODEL", "sarvam-105b")
_sarvam_client = None


def _get_sarvam_client():
    global _sarvam_client
    if _sarvam_client is None:
        from sarvamai import SarvamAI
        _sarvam_client = SarvamAI(api_subscription_key=os.getenv("SARVAM_API_KEY"))
    return _sarvam_client


def get_active_backend() -> str:
    """Returns the label of whichever backend _generate_json_text will
    actually call for this process's current env config. Exists so
    observability code (nodes/parameter_node.py's trace["source"]) reports
    the real backend instead of a hardcoded string."""
    return os.getenv("MODEL_BACKEND", "gemini")


def _generate_json_text(system_prompt: str, query: str) -> str:
    """Returns the raw JSON text response from whichever backend
    MODEL_BACKEND selects. Callers parse the text themselves (json.loads)
    rather than getting a schema-validated object back -- Sarvam/Qwen have
    no response_schema= equivalent, so all three paths are normalized to
    "raw text in, raw text out" here rather than special-casing one."""
    backend = os.getenv("MODEL_BACKEND", "gemini")

    if backend == "sarvam":
        response = _get_sarvam_client().chat.completions(
            messages=[
                {
                    "role": "system",
                    "content": system_prompt + "\n\nReturn ONLY the raw JSON "
                    "object as your entire response -- no markdown code "
                    "fences, no explanation, no extra text.",
                },
                {"role": "user", "content": query},
            ],
            model=_SARVAM_MODEL,
            reasoning_effort="low",
        )
        text = (response.choices[0].message.content or "").strip()
        # Defensive: Sarvam has no hard JSON-only constraint the way
        # Gemini's response_mime_type does, so still strip markdown fences
        # if it wraps the JSON in ```json ... ``` anyway.
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```\s*$", "", text, flags=re.IGNORECASE)
        return text

    if backend == "qwen":
        from agents.backends.qwen_llm import generate_sync as _qwen_generate_sync
        text = _qwen_generate_sync(
            [
                {
                    "role": "system",
                    "content": system_prompt + "\n\nReturn ONLY the raw JSON "
                    "object as your entire response -- no markdown code "
                    "fences, no explanation, no extra text.",
                },
                {"role": "user", "content": query},
            ],
            max_new_tokens=300,
        ).strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```\s*$", "", text, flags=re.IGNORECASE)
        return text

    response = client.models.generate_content(
        model="gemini-flash-latest",
        contents=query,
        config={
            "system_instruction": system_prompt,
            "temperature": 0,
            "response_mime_type": "application/json",
            "response_schema": ParameterExtractionResponse,
        },
    )
    if not response.text:
        raise ValueError("Gemini returned an empty response.")
    return response.text

BASE_PROMPT_PATH = Path(
    "prompts/base_prompt.txt"
)

EXTRACTION_PROMPT_PATH = Path(
    "prompts/parameter_extraction_prompt.txt"
)

VALID_TRANSACTION_TYPES = {
    "Dr",
    "Cr",
}

# Same gate _layer2 / _resolve_span_to_field (fast_param_extractor.py) already
# apply to their own merchant resolutions: resolve_merchant() returns
# unresolvable input UNCHANGED, not None, so a membership check is the only
# thing standing between a garbled/hallucinated merchant string and the final
# filter value. Built from KNOWN_MERCHANTS directly (not fast_param_extractor's
# _KNOWN_MERCHANT_SET) to avoid a circular import.
_KNOWN_MERCHANT_SET = set(KNOWN_MERCHANTS)

# The 11 category values that actually exist in the database. Gemini is
# instructed (via parameter_extraction_prompt.txt) to only ever use these
# exact strings, but we still defensively re-map free-text synonyms here
# in case it drifts — e.g. "food" -> "Food & Dining", "travel" ->
# "Travel & Hotels", "groceries" -> "Grocery". This is what makes
# "show my spending on food and travel" actually work: previously
# `category` was a single string with no whitelist, so two-category
# requests either collapsed to one category or produced a literal string
# like "food and travel" that matched zero rows.
VALID_CATEGORIES = {
    "Cashback",
    "Education",
    "Entertainment",
    "Food & Dining",
    "Fuel",
    "Grocery",
    "Healthcare",
    "Shopping & E-commerce",
    "Transportation",
    "Travel & Hotels",
    "Utilities, Rent & Insurance",
}

# Keyword/synonym -> canonical category. Keys are lowercase. Checked via
# substring containment against each free-text token, so "food", "dining",
# "restaurant", "eating out" all resolve to "Food & Dining".
CATEGORY_KEYWORD_MAP: dict[str, str] = {
    "food": "Food & Dining",
    "dining": "Food & Dining",
    "restaurant": "Food & Dining",
    "eating": "Food & Dining",
    "swiggy": "Food & Dining",
    "zomato": "Food & Dining",

    "travel": "Travel & Hotels",
    "hotel": "Travel & Hotels",
    "flight": "Travel & Hotels",
    "trip": "Travel & Hotels",
    "vacation": "Travel & Hotels",

    "shopping": "Shopping & E-commerce",
    "ecommerce": "Shopping & E-commerce",
    "e-commerce": "Shopping & E-commerce",
    "online shopping": "Shopping & E-commerce",

    "grocery": "Grocery",
    "groceries": "Grocery",
    "supermarket": "Grocery",

    "fuel": "Fuel",
    "petrol": "Fuel",
    "diesel": "Fuel",
    "gas": "Fuel",

    "transport": "Transportation",
    "transportation": "Transportation",
    "cab": "Transportation",
    "taxi": "Transportation",
    "ride": "Transportation",

    "entertainment": "Entertainment",
    "movie": "Entertainment",
    "streaming": "Entertainment",

    "health": "Healthcare",
    "healthcare": "Healthcare",
    "medical": "Healthcare",
    "pharmacy": "Healthcare",
    "hospital": "Healthcare",

    "education": "Education",
    "tuition": "Education",
    "course": "Education",

    "utilities": "Utilities, Rent & Insurance",
    "utility": "Utilities, Rent & Insurance",
    "rent": "Utilities, Rent & Insurance",
    "insurance": "Utilities, Rent & Insurance",
    # Telecom / mobile bills post as "Utilities, Rent & Insurance" (verified in
    # the DB for Airtel/Jio). "phone bill" already resolves via Gemini; add the
    # bare synonyms the map was missing so "mobile"/"telecom" don't return zero
    # results. Multi-word "phone bill" keys avoid over-matching "headphones".
    "mobile": "Utilities, Rent & Insurance",
    "telecom": "Utilities, Rent & Insurance",
    "cellphone": "Utilities, Rent & Insurance",
    "broadband": "Utilities, Rent & Insurance",
    "recharge": "Utilities, Rent & Insurance",
    "phone bill": "Utilities, Rent & Insurance",
    "mobile bill": "Utilities, Rent & Insurance",

    "cashback": "Cashback",
    "reward": "Cashback",
}


def _normalize_categories(raw: list[str] | str | None) -> list[str] | None:
    """
    Map Gemini's free-text category guess(es) to the canonical DB category
    list. Accepts either a list (new schema) or a stray single string
    (defensive, in case Gemini ignores the schema) and always returns a
    deduplicated list of valid categories or None.

    Splits on "and"/"," so a single string like "food and travel" or
    "shopping, groceries" is broken into separate lookups even if Gemini
    didn't return a proper list.
    """
    if raw is None:
        return None

    if isinstance(raw, str):
        # Defensive split in case Gemini collapsed multiple categories into
        # one string despite the schema asking for a list.
        raw = re.split(r"\s*(?:,|and)\s*", raw)

    resolved: list[str] = []
    for item in raw:
        if not item:
            continue
        token = item.strip().lower()

        # Already a canonical value (case-insensitive exact match)
        exact = next(
            (c for c in VALID_CATEGORIES if c.lower() == token), None
        )
        if exact:
            if exact not in resolved:
                resolved.append(exact)
            continue

        # Keyword/synonym match
        mapped = CATEGORY_KEYWORD_MAP.get(token)
        if mapped is None:
            # Try substring containment both directions for partial phrases
            # like "online shopping" or "swiggy orders"
            for keyword, canonical in CATEGORY_KEYWORD_MAP.items():
                if keyword in token or token in keyword:
                    mapped = canonical
                    break

        if mapped and mapped not in resolved:
            resolved.append(mapped)

    return resolved or None

VALID_SORT_FIELDS = {
    "transaction_date",
    "amount",
}

VALID_SORT_ORDERS = {
    "ASC",
    "DESC",
}

class FilterClauseModel(BaseModel):
    merchant: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    min_amount: float | None = None
    max_amount: float | None = None


class ParameterExtractionResponse(
    BaseModel):

    start_date: str | None = None

    end_date: str | None = None

    merchant: str | None = None

    # Companion to `merchant` for multi-merchant inquiries ("swiggy and
    # amazon"). Gemini returns a single merchant in `merchant`, or several in
    # `merchants`; only the inquiry SQL path consumes the list.
    merchants: list[str] | None = None

    # Gemini may return one or more category words/phrases; normalize_response
    # maps each to the canonical DB category values via CATEGORY_KEYWORD_MAP.
    category: list[str] | None = None

    transaction_type: str | None = None

    decline_type: str | None = None

    min_amount: float | None = None

    max_amount: float | None = None

    # Schema-evolution fields (not yet requested of Gemini via the extraction
    # prompt -- populated today only by fast_param_extractor's own assembled
    # response dict / a future local span extractor. Present here so a
    # response carrying them still parses/validates cleanly; optional and
    # None by default keeps every existing extraction path byte-identical.
    exclude_merchants: list[str] | None = None
    exclude_categories: list[str] | None = None
    clauses: list[FilterClauseModel] | None = None

    sort_by: str = "transaction_date"

    sort_order: str = "DESC"

    limit: int | None = None




def build_system_prompt(
    intent: str,
) -> str:
    """
    Build the system prompt for
    parameter extraction.
    """

    with open(
        BASE_PROMPT_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        base_prompt = file.read()

    with open(
        EXTRACTION_PROMPT_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        extraction_prompt = file.read()

    today = date.today().isoformat()
    
    return (
        base_prompt
        + "\n\n"
        + extraction_prompt
        + f"\n\nDetected Intent: {intent.upper()}"
        + f"\nToday's Date: {today}"
    )


# ---------------------------------------------------------------------------
# Model-fallback date-plausibility gate
# ---------------------------------------------------------------------------
# Confirmed live (2026-08-04 follow-up, see DECISIONS.md): the model-fallback
# call occasionally returns a date with the correct month/day but a year off
# by one (e.g. today=2026-08-04, a "last week"/"this month" clause resolving
# to 2025-07/08 instead of 2026-07/08) despite the prompt's injected "Today's
# Date". pipeline_authority_callback (agents/agent.py) forces these
# pipeline-resolved dates onto the tool call verbatim -- it enforces
# pipeline-vs-model authority, it does not validate plausibility, so a bad
# year sails straight through to the customer. This gate catches it at the
# source instead: none of this app's relative-date vocabulary (yesterday,
# this/last week, this/last month, this/last quarter, last N days) should
# ever resolve into a year before today's, EXCEPT a genuine "last month"/
# "last quarter"/"last week" asked in Jan-Mar (which legitimately crosses
# into the previous year) or a query that explicitly says so ("last year",
# "a year ago", or a literal 4-digit year).
_YEAR_SIGNAL_RE = re.compile(
    r"\b(?:last|past|previous)\s+year\b|\b(?:a|one)\s+year\s+ago\b|\b(19|20)\d{2}\b",
    re.IGNORECASE,
)


def _year_signal_present(query: str) -> bool:
    return bool(_YEAR_SIGNAL_RE.search(query))


def _date_looks_hallucinated(value, today: date, query: str) -> bool:
    if not value:
        return False
    try:
        d = datetime.strptime(value, "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return False  # let validate_response's own format check handle this
    if d.year >= today.year:
        return False
    if d.year == today.year - 1 and today.month <= 3:
        return False  # legitimate Jan-Mar year-boundary crossing
    return not _year_signal_present(query)


def date_looks_hallucinated(value, today: date, query: str) -> bool:
    """Public entry point for _date_looks_hallucinated. Used by
    agents/agent.py's pipeline_authority_callback to validate the MODEL's
    OWN clause dates for the case where the pipeline resolved no clauses at
    all this turn -- Pass 1's "force pipeline_clauses wholesale" branch only
    fires when pipeline_clauses is non-empty, and clauses isn't covered by
    Pass 2's per-field authority list either, so a hallucinated year in the
    model's own invented clauses array would otherwise reach the DB
    unvalidated (confirmed live 2026-08-04, see DECISIONS.md)."""
    return _date_looks_hallucinated(value, today, query)


def _response_dates_plausible(response_json: dict, today: date, query: str) -> bool:
    for field in ("start_date", "end_date"):
        if _date_looks_hallucinated(response_json.get(field), today, query):
            return False
    for clause in response_json.get("clauses") or []:
        for field in ("start_date", "end_date"):
            if _date_looks_hallucinated(clause.get(field), today, query):
                return False
    return True


def _clear_hallucinated_dates(response_json: dict, today: date, query: str) -> None:
    """Mutates response_json in place. A date that still looks hallucinated
    after the retry budget is exhausted is cleared to None -- a missing date
    filter degrades to a broader/default-windowed query, which is safer than
    confidently serving the wrong year to the customer."""
    for field in ("start_date", "end_date"):
        if _date_looks_hallucinated(response_json.get(field), today, query):
            log.warning(
                "clearing implausible %s=%r from model-fallback response "
                "(query=%r) -- looks like a hallucinated year, not a "
                "genuine old-date request",
                field, response_json.get(field), query,
            )
            response_json[field] = None
    for clause in response_json.get("clauses") or []:
        for field in ("start_date", "end_date"):
            if _date_looks_hallucinated(clause.get(field), today, query):
                log.warning(
                    "clearing implausible clause %s=%r (merchant=%r, "
                    "query=%r) -- looks like a hallucinated year",
                    field, clause.get(field), clause.get("merchant"), query,
                )
                clause[field] = None


def extract_parameters(
    query: str,
    intent: str,
) -> TransactionFilters:
    """
    Extract structured parameters from the user's query.

    L2 cache check runs first — for identical (query, intent) pairs the
    Gemini API call is skipped entirely. Gemini is called with temperature=0
    so its output is deterministic for the same input; caching is safe.

    Retries once on transient network errors (e.g. ServerDisconnectedError)
    or invalid JSON, and again (same 2-attempt budget) if the response's
    dates look hallucinated (_response_dates_plausible) -- see the
    model-fallback date-plausibility gate above. A field still implausible
    after the retry is cleared to None rather than served wrong.
    """
    # ── L2 cache check ────────────────────────────────────────────────────────
    cached = get_params(query, intent)
    if cached is not None:
        # Rebuild TransactionFilters from the cached dict
        return validate_response(cached)

    # ── Model call (Gemini by default, or MODEL_BACKEND=sarvam) ──────────────
    system_prompt = build_system_prompt(intent)
    today = date.today()

    last_error = None
    response_json = None
    for attempt in range(2):
        try:
            response_text = _generate_json_text(system_prompt, query)
        except Exception as error:
            last_error = error
            if attempt == 0:
                log.warning(
                    "extract_parameters: %s call failed (%s: %s), retrying once",
                    get_active_backend(), error.__class__.__name__, str(error)[:150],
                )
                continue
            raise RuntimeError(
                f"Parameter extraction failed after retry: {error}"
            ) from error

        try:
            candidate = json.loads(response_text)
        except json.JSONDecodeError as error:
            last_error = error
            if attempt == 0:
                log.warning(
                    "extract_parameters: %s returned non-JSON (%s), retrying once",
                    get_active_backend(), str(error)[:150],
                )
                continue
            raise ValueError(f"Invalid JSON from model:\n{response_text}") from error

        response_json = candidate
        if _response_dates_plausible(response_json, today, query) or attempt == 1:
            break
        log.warning(
            "extract_parameters: %s response had an implausible date, retrying once",
            get_active_backend(),
        )

    _clear_hallucinated_dates(response_json, today, query)
    response_json = normalize_response(response_json)
    filters = validate_response(response_json)

    # ── L2 cache write ────────────────────────────────────────────────────────
    # Store the normalised JSON dict (pre-validate_response), not the
    # dataclass — JSON-safe, and validate_response is re-run on cache hit
    # above to reconstruct the dataclass cleanly.
    set_params(query, intent, response_json)

    return filters


# ---------------------------------------------------------------------------
# Phase 6 — narrow partial extraction (only the fields the fast path
# couldn't confidently resolve, not a full re-derivation)
# ---------------------------------------------------------------------------

PARTIAL_EXTRACTION_PROMPT_PATH = Path("prompts/partial_extraction_prompt.txt")

# One rule block per field, adapted verbatim from parameter_extraction_
# prompt.txt's own per-field sections -- only the sections for the fields
# actually missing this turn get included in the composed prompt, which is
# the entire point (a query missing only "merchant" gets just the Merchant
# rules, not the full Dates/Category/Decline/Amounts rule set too).
_PARTIAL_FIELD_RULES: dict[str, str] = {
    "start_date": (
        "Dates\n"
        "* Convert all dates to YYYY-MM-DD format.\n"
        "* Resolve relative dates using today's date supplied below.\n"
        "* Examples: \"today\", \"yesterday\", \"last week\" (7 days ago to "
        "yesterday), \"this month\", \"last month\", \"last 30 days\"."
    ),
    "merchant": (
        "Merchant\n"
        "* Extract only the merchant or business name, no extra words.\n"
        "* If the customer names a SINGLE merchant, put it in \"merchant\" "
        "and leave \"merchants\" null.\n"
        "* If the customer names MULTIPLE merchants, leave \"merchant\" "
        "null and return ALL of them as a list in \"merchants\"."
    ),
    "category": (
        "Category\n"
        "Extract only if explicitly requested or clearly implied. Return a "
        "LIST of one or more of these exact values, never invent your own "
        "category text:\n"
        "  \"Food & Dining\", \"Travel & Hotels\", \"Shopping & E-commerce\", "
        "\"Grocery\", \"Fuel\", \"Transportation\", \"Entertainment\", "
        "\"Healthcare\", \"Education\", \"Utilities, Rent & Insurance\", "
        "\"Cashback\"\n"
        "If more than one category is mentioned, return ALL of them as "
        "separate list items."
    ),
    "transaction_type": (
        "Transaction Type\n"
        "Valid values only: \"Dr\" (debit/spend/purchase), \"Cr\" "
        "(credit/refund/reversal/cashback). Otherwise null."
    ),
    "decline_type": (
        "Decline Type\n"
        "Valid values only: \"authentication\" (OTP/3DS/verification "
        "failure), \"authorization\" (insufficient credit, limit exceeded, "
        "issuer blocked). If unspecified, return null."
    ),
    "min_amount": (
        "Amounts\n"
        "Return numeric values only (no currency symbols, no commas), e.g. "
        "₹1,250.75 → 1250.75."
    ),
    "exclude_merchants": (
        "Excluded Merchants\n"
        "If the customer excludes a merchant (\"not from amazon\", "
        "\"except swiggy\"), return it in \"exclude_merchants\" as a list, "
        "and leave \"merchant\"/\"merchants\" null for that value."
    ),
    "exclude_categories": (
        "Excluded Categories\n"
        "If the customer excludes a category (\"everything except "
        "groceries\"), return it in \"exclude_categories\" as a list."
    ),
}
# Shared rule blocks for fields that describe the same underlying rule.
_PARTIAL_FIELD_RULES["end_date"] = _PARTIAL_FIELD_RULES["start_date"]
_PARTIAL_FIELD_RULES["max_amount"] = _PARTIAL_FIELD_RULES["min_amount"]
_PARTIAL_FIELD_RULES["merchants"] = _PARTIAL_FIELD_RULES["merchant"]


def build_partial_prompt(
    intent: str, already_resolved: dict, missing_fields: list[str],
) -> str:
    """Compose the narrow system prompt: fixed already-resolved context +
    rules for ONLY the fields being asked for. Separate prompt file from
    build_system_prompt's full extraction prompt, per the Phase 6 design --
    the two are never mixed into one call."""
    with open(PARTIAL_EXTRACTION_PROMPT_PATH, "r", encoding="utf-8") as file:
        header = file.read()

    already_lines = "\n".join(
        f"  {k}: {json.dumps(v)}" for k, v in already_resolved.items()
        if v is not None
    ) or "  (none)"

    seen_rules: list[str] = []
    for field in missing_fields:
        rule = _PARTIAL_FIELD_RULES.get(field)
        if rule and rule not in seen_rules:
            seen_rules.append(rule)
    rule_text = "\n\n".join(seen_rules)

    today = date.today().isoformat()
    return (
        header
        + f"\n\nAlready-resolved fields (fixed context -- do not re-derive "
          f"or overwrite these):\n{already_lines}"
        + f"\n\nFields you need to extract: {', '.join(missing_fields)}"
        + (f"\n\nExtraction rules for those fields:\n\n{rule_text}" if rule_text else "")
        + f"\n\nDetected Intent: {intent.upper()}"
        + f"\nToday's Date: {today}"
    )


def extract_missing_parameters(
    query: str, intent: str, already_resolved: dict, missing_fields: list[str],
) -> tuple[TransactionFilters, str]:
    """Narrow model-fallback call (whatever backend get_active_backend()
    reports): only asks for `missing_fields`, with everything the fast path
    already confidently resolved passed as fixed context. The response is
    merged back into `already_resolved` touching ONLY the requested fields
    -- an already-confident value is never overwritten even if the model's
    response happens to also guess at it. Every merchant value (scalar,
    list, or exclusion) still funnels through normalize_response's
    _KNOWN_MERCHANT_SET validation gate, same as every other path.

    Returns (filters, system_prompt) -- the prompt is returned so callers can
    measure its real token cost against the full-extraction prompt (Phase 6
    step 5) without re-deriving it. Same date-plausibility retry/clear as
    extract_parameters (see the model-fallback date-plausibility gate
    above) applies to start_date/end_date when they're among missing_fields."""
    system_prompt = build_partial_prompt(intent, already_resolved, missing_fields)
    today = date.today()

    last_error = None
    response_json = None
    for attempt in range(2):
        try:
            response_text = _generate_json_text(system_prompt, query)
        except Exception as error:
            last_error = error
            if attempt == 0:
                log.warning(
                    "extract_missing_parameters: %s call failed (%s: %s), "
                    "retrying once",
                    get_active_backend(), error.__class__.__name__, str(error)[:150],
                )
                continue
            raise RuntimeError(
                f"Partial parameter extraction failed after retry: {error}"
            ) from error

        try:
            candidate = json.loads(response_text)
        except json.JSONDecodeError as error:
            last_error = error
            if attempt == 0:
                log.warning(
                    "extract_missing_parameters: %s returned non-JSON (%s), "
                    "retrying once",
                    get_active_backend(), str(error)[:150],
                )
                continue
            raise ValueError(f"Invalid JSON from model:\n{response_text}") from error

        response_json = candidate
        if _response_dates_plausible(response_json, today, query) or attempt == 1:
            break
        log.warning(
            "extract_missing_parameters: %s response had an implausible "
            "date, retrying once",
            get_active_backend(),
        )

    _clear_hallucinated_dates(response_json, today, query)
    response_json = normalize_response(response_json)

    merged_response = dict(already_resolved)
    for field in missing_fields:
        merged_response[field] = response_json.get(field)
    merged_response.setdefault("sort_by", "transaction_date")
    merged_response.setdefault("sort_order", "DESC")
    merged_response.setdefault("limit", None)
    merged_response.setdefault("clauses", None)

    filters = validate_response(merged_response)
    return filters, system_prompt


def parse_response(
    response,
) -> dict:
    """
    Parse Gemini's JSON response.
    """

    if not response.text:

        raise ValueError(
            "Gemini returned an empty response."
        )

    try:

        return json.loads(
            response.text
        )

    except json.JSONDecodeError as error:

        raise ValueError(
            f"Invalid JSON from Gemini:\n{response.text}"
        ) from error
    


def normalize_response(
    response: dict,
) -> dict:
    """
    Normalize Gemini output into the
    application's expected format.
    """

    if response is None:
        return {}

    normalized = response.copy()

    transaction_type = normalized.get(
        "transaction_type"
    )

    if transaction_type:

        transaction_type = (
            transaction_type
            .strip()
            .lower()
        )

        transaction_map = {
            "debit": "Dr",
            "dr": "Dr",
            "credit": "Cr",
            "cr": "Cr",
        }

        normalized[
            "transaction_type"
        ] = transaction_map.get(
            transaction_type,
            transaction_type,
        )


    decline_type = normalized.get(
        "decline_type"
    )

    if decline_type:

        decline_type = (
            decline_type
            .strip()
            .lower()
        )

        normalized[
            "decline_type"
        ] = decline_type

    sort_order = normalized.get(
        "sort_order"
    )

    if sort_order:

        sort_order = (
            sort_order
            .strip()
            .lower()
        )

        order_map = {
            "ascending": "ASC",
            "asc": "ASC",
            "descending": "DESC",
            "desc": "DESC",
        }

        normalized[
            "sort_order"
        ] = order_map.get(
            sort_order,
            sort_order.upper(),
        )

    merchant = normalized.get(
        "merchant"
    )

    if merchant:
        canonical = resolve_merchant(merchant.strip())
        # resolve_merchant() returns unresolvable input UNCHANGED (not None),
        # so without this gate a garbled/hallucinated string sails straight
        # into the final filter as if it were a validated merchant.
        normalized["merchant"] = canonical if canonical in _KNOWN_MERCHANT_SET else None

    # Multi-merchant inquiry: canonicalize each name and dedup, mirroring the
    # single-merchant path above. Only the fast path populates this today.
    merchants = normalized.get("merchants")
    if merchants:
        resolved_merchants: list[str] = []
        for m in merchants:
            if not m:
                continue
            canonical = resolve_merchant(m.strip())
            if canonical in _KNOWN_MERCHANT_SET and canonical not in resolved_merchants:
                resolved_merchants.append(canonical)
        normalized["merchants"] = resolved_merchants or None

    normalized["category"] = _normalize_categories(
        normalized.get("category")
    )

    # Exclusion companions — same canonicalization as the inclusion fields
    # above (resolve_merchant for merchants, CATEGORY_KEYWORD_MAP for
    # categories), so "not from amazon" and "from amazon" resolve the
    # merchant name identically; only which field it lands in differs.
    exclude_merchants = normalized.get("exclude_merchants")
    if exclude_merchants:
        resolved_excludes: list[str] = []
        for m in exclude_merchants:
            if not m:
                continue
            canonical = resolve_merchant(m.strip())
            if canonical in _KNOWN_MERCHANT_SET and canonical not in resolved_excludes:
                resolved_excludes.append(canonical)
        normalized["exclude_merchants"] = resolved_excludes or None

    normalized["exclude_categories"] = _normalize_categories(
        normalized.get("exclude_categories")
    )

    # Clauses: each clause's own merchant gets the same resolve_merchant pass;
    # dates/amounts are trusted as-is (already YYYY-MM-DD / numeric by the
    # time they reach here, same as the flat fields).
    clauses = normalized.get("clauses")
    if clauses:
        normalized_clauses = []
        for clause in clauses:
            clause = dict(clause)
            if clause.get("merchant"):
                canonical = resolve_merchant(clause["merchant"].strip())
                clause["merchant"] = canonical if canonical in _KNOWN_MERCHANT_SET else None
            normalized_clauses.append(clause)
        normalized["clauses"] = normalized_clauses


    sort_by = normalized.get(
        "sort_by"
    )

    if sort_by:

        sort_by = (
            sort_by
            .strip()
            .lower()
        )

        sort_map = {
            "date": "transaction_date",
            "transaction date": "transaction_date",
            "transaction_date": "transaction_date",
            "amount": "amount",
            # Remap invalid sort fields to safe default
            "merchant": "transaction_date",
            "category": "transaction_date",
        }

        normalized[
            "sort_by"
        ] = sort_map.get(
            sort_by,
            sort_by,
        )

    return normalized


def validate_response(
    response: dict,
) -> TransactionFilters:
    """
    Validate and convert the
    Gemini response.
    """

    transaction_type = response.get(
        "transaction_type"
    )

    if (
        transaction_type is not None
        and transaction_type not in VALID_TRANSACTION_TYPES
    ):
        raise ToolValidationError(
            code="INVALID_TRANSACTION_TYPE",
            message=f"Invalid transaction type: {transaction_type}",
        )

    sort_by = response.get(
        "sort_by",
        "transaction_date",
    )

    if sort_by not in VALID_SORT_FIELDS:
        raise ToolValidationError(
            code="INVALID_SORT_FIELD",
            message=f"Invalid sort field: {sort_by}",
        )

    sort_order = response.get(
        "sort_order",
        "DESC",
    )

    if sort_order not in VALID_SORT_ORDERS:
        raise ToolValidationError(
            code="INVALID_SORT_ORDER",
            message=f"Invalid sort order: {sort_order}",
        )

    min_amount = response.get(
        "min_amount"
    )

    max_amount = response.get(
        "max_amount"
    )

    limit = response.get(
        "limit"
    )

    if (
        limit is not None
        and limit <= 0
    ):
        raise ToolValidationError(
            code="INVALID_LIMIT",
            message="Limit must be greater than zero.",
        )

    if (
        min_amount is not None
        and min_amount < 0
    ):
        raise ToolValidationError(
            code="INVALID_MIN_AMOUNT",
            message="Minimum amount cannot be negative.",
        )

    if (
        max_amount is not None
        and max_amount < 0
    ):
        raise ToolValidationError(
            code="INVALID_MAX_AMOUNT",
            message="Maximum amount cannot be negative.",
        )

    if (
        min_amount is not None
        and max_amount is not None
        and min_amount > max_amount
    ):
        raise ToolValidationError(
            code="INVALID_AMOUNT_RANGE",
            message="Minimum amount cannot exceed maximum amount.",
        )

    start_date = response.get(
        "start_date"
    )

    end_date = response.get(
        "end_date"
    )

    if (
        start_date is not None
        and end_date is not None
    ):
        try:

            start = datetime.strptime(
                start_date,
                "%Y-%m-%d",
            )

            end = datetime.strptime(
                end_date,
                "%Y-%m-%d",
            )

        except ValueError as error:

            raise ToolValidationError(
                code="INVALID_DATE_FORMAT",
                message="Dates must be in YYYY-MM-DD format.",
            ) from error

        if start > end:

            raise ToolValidationError(
                code="INVALID_DATE_RANGE",
                message="Start date cannot be after end date.",
            )

    clauses = response.get("clauses")
    clause_objs = (
        [FilterClause(**clause) for clause in clauses]
        if clauses
        else None
    )

    return TransactionFilters(
        start_date=start_date,
        end_date=end_date,
        merchant=response.get(
            "merchant"
        ),
        merchants=response.get(
            "merchants"
        ),
        category=response.get(
            "category"
        ),
        transaction_type=transaction_type,
        decline_type=response.get(
            "decline_type"
        ),
        min_amount=min_amount,
        max_amount=max_amount,
        exclude_merchants=response.get("exclude_merchants"),
        exclude_categories=response.get("exclude_categories"),
        clauses=clause_objs,
        sort_by=sort_by,
        sort_order=sort_order,
        limit=limit,
    )
