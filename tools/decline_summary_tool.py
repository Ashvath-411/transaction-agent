from datetime import datetime, date, timedelta
from typing import Any, Optional
from decimal import Decimal
from utils.json_serializer import make_json_safe
from errors.exceptions import ToolValidationError
from db.db import get_connection
from google.adk.tools import ToolContext
from cache.redis_cache import get_sql, set_sql

MAX_DATE_RANGE_DAYS = 31

VALID_DECLINE_TYPES = {
    "authentication",
    "authorization",
}

def validate_inputs(
    start_date: Optional[str],
    end_date: Optional[str],
    merchant: Optional[str],
    amount: Optional[float],
    decline_type: Optional[str],
) -> None:
    """
    Validate all user inputs before querying the database.
    """

    if (start_date is None) != (end_date is None):
        raise ToolValidationError(
            code="BOTH_DATES_REQUIRED",
            message="Both start date and end date must be provided together.",
        )

    if start_date and end_date:

        try:
            start = datetime.strptime(
                start_date,
                "%Y-%m-%d"
            )

            end = datetime.strptime(
                end_date,
                "%Y-%m-%d"
            )

        except ValueError:
            raise ToolValidationError(
                code="INVALID_DATE_FORMAT",
                message="Dates must be in YYYY-MM-DD format.",
            )

        if start > end:
            raise ToolValidationError(
                code="INVALID_DATE_RANGE",
                message="The start date cannot be after the end date.",
            )

        if (end - start).days > MAX_DATE_RANGE_DAYS:
            raise ToolValidationError(
                code="DATE_RANGE_EXCEEDED",
                message=(
                    f"You can search declines for a maximum of "
                    f"{MAX_DATE_RANGE_DAYS} days at a time."
                ),
            )

    if (
        start_date is None
        and merchant is None
        and amount is None
        and decline_type is None
    ):
        raise ToolValidationError(
            code="AT_LEAST_ONE_FILTER_REQUIRED",
            message=(
                "Provide at least one filter such as a date range, "
                "merchant, amount, or decline type."
            ),
        )

    if (
        decline_type is not None
        and decline_type not in VALID_DECLINE_TYPES
    ):
        raise ToolValidationError(
            code="INVALID_DECLINE_TYPE",
            message="Decline type must be 'authentication' or 'authorization'.",
        )

def build_conditions(
    start_date: Optional[str],
    end_date: Optional[str],
    merchant: Optional[str],
    amount: Optional[float],
) -> tuple[list[str], list[Any]]:
    """
    Build reusable SQL WHERE conditions.
    """

    conditions = []
    params = []

    if start_date and end_date:

        conditions.append(
            "decline_date BETWEEN %s AND %s"
        )

        params.extend([
            start_date,
            end_date,
        ])

    if merchant:
        conditions.append(
            "LOWER(merchant) LIKE %s"
        )

        params.append(
            f"%{merchant.lower()}%"
        )
    if amount is not None:

        conditions.append(
            "ABS(amount - %s) < 200"
        )

        params.append(amount)

    return conditions, params


def execute_decline_query(
    query: str,
    params: list[Any],
) -> list[dict]:
    """
    Execute a decline query and return the results.
    """

    conn = get_connection()
    cursor = conn.cursor()

    try:
        cursor.execute(
            query,
            params,
        )

        rows = cursor.fetchall()

        columns = [
            description[0]
            for description in cursor.description
        ]

        results = []

        for row in rows:

            record = dict(zip(columns, row))

            results.append(
                make_json_safe(record)
            )

        return results

    finally:
        cursor.close()
        conn.close()



DECLINE_DISPLAY_LIMIT = 15


def fetch_count(
    table_name: str,
    conditions: list[str],
    params: list[Any],
) -> int:
    """
    Return the total number of matching rows without fetching full records.
    Used to show "Showing 15 of N declined transactions."
    """
    count_query = f"SELECT COUNT(*) FROM {table_name}"

    if conditions:
        count_query += " WHERE " + " AND ".join(conditions)

    conn = get_connection()
    cursor = conn.cursor()

    try:
        cursor.execute(count_query, params)
        row = cursor.fetchone()
        return row[0] if row else 0
    finally:
        cursor.close()
        conn.close()


def get_latest_decline_date() -> date:
    """
    Returns the most recent decline_date across both tables. Used to anchor
    the default 30-day window to the data's own recency instead of
    date.today() — a fixed sample dataset ages past any today()-anchored
    window as real time passes, silently returning zero results forever.
    Falls back to today() if both tables are empty.
    """
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            "SELECT MAX(d) FROM ("
            "  SELECT MAX(decline_date) AS d FROM authentication_declines"
            "  UNION ALL"
            "  SELECT MAX(decline_date) AS d FROM authorization_declines"
            ") combined"
        )
        row = cursor.fetchone()
        return row[0] if row and row[0] else date.today()
    finally:
        cursor.close()
        conn.close()


def fetch_declines(
    table_name: str,
    conditions: list[str],
    params: list[Any],
    limit: int = DECLINE_DISPLAY_LIMIT,
) -> tuple[list[dict], int]:
    """
    Retrieve up to *limit* decline records from a specific table,
    plus the real total match count.

    Returns:
        (records, total_count)
    """
    total = fetch_count(table_name, conditions, params)

    query = f"SELECT * FROM {table_name}"

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += " ORDER BY decline_date DESC LIMIT %s"

    records = execute_decline_query(query, params + [limit])
    return records, total


def fetch_declines_internal(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    merchant: Optional[str] = None,
    min_amount: Optional[float] = None,
    max_amount: Optional[float] = None,
    limit: int = 50,
    decline_type: Optional[str] = None,
    amount: Optional[float] = None,
) -> list[dict]:
    """
    Direct Python call for pipeline use — bypasses the ADK tool wrapper.

    Combines authentication + authorization declines, normalized so
    transaction_selector() can resolve against them (Bug 4). When `decline_type`
    is given, ONLY that table is read (the decline-flow "only that type is ever
    shown" principle); when None, both are read. Each record is tagged with its
    own `decline_type` so callers can group by type and know a selected record's
    type without re-querying. `amount` uses the same fuzzy ±200 charge-lookup
    match the tool exposes (a customer's "1434" should find a ₹1434.46 decline);
    `min_amount`/`max_amount` remain exact bounds for range queries.
    """
    conditions, params = build_conditions(start_date, end_date, merchant, amount)
    if min_amount is not None:
        conditions.append("amount >= %s")
        params.append(min_amount)
    if max_amount is not None:
        conditions.append("amount <= %s")
        params.append(max_amount)

    combined: list[dict] = []
    if decline_type in (None, "authentication"):
        auth, _ = fetch_declines("authentication_declines", conditions, params, limit=limit)
        for r in auth:
            r["decline_type"] = "authentication"
        combined.extend(auth)
    if decline_type in (None, "authorization"):
        authz, _ = fetch_declines("authorization_declines", conditions, params, limit=limit)
        for r in authz:
            r["decline_type"] = "authorization"
        combined.extend(authz)
    return _normalize_for_selection(combined)


# Fields shown in LIST MODE — just enough to identify a decline at a
# glance. Full detail (reason, recommendation, decline code, category) is
# only shown once the customer asks about a specific one (Bug 7).
_LIST_MODE_FIELDS = frozenset({
    "decline_date", "amount", "merchant",
    "transaction_date", "transaction_description",
})


def _strip_detail_fields(record: dict, decline_type_label: str) -> dict:
    stripped = {k: v for k, v in record.items() if k in _LIST_MODE_FIELDS}
    stripped["type"] = decline_type_label
    stripped["status"] = "Declined"
    return stripped


def _normalize_for_selection(records: list[dict]) -> list[dict]:
    """
    transaction_selector() expects "transaction_date", "transaction_description",
    and "amount" keys (the successful_transactions shape). Decline records use
    "decline_date" and "merchant" instead. Add aliases (without dropping the
    originals) so follow-up references like "the second one" or "the Swiggy
    one" resolve correctly against decline results too.
    """
    normalized = []
    for record in records:
        aliased = dict(record)
        aliased.setdefault("transaction_date", record.get("decline_date"))
        aliased.setdefault("transaction_description", record.get("merchant"))
        normalized.append(aliased)
    return normalized


def decline_summary_tool(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    merchant: Optional[str] = None,
    amount: Optional[float] = None,
    decline_type: Optional[str] = None,
    detail_mode: bool = False,
    limit: Optional[int] = None,
    tool_context: ToolContext = None,
) -> dict:
    """
    Retrieve the customer's DECLINED or FAILED card transactions.

    Covers authentication failures (OTP, 3D Secure, bank-app verification) and
    authorization failures (credit limit, issuer blocked, transaction type not
    enabled). Use this when the customer asks about a declined, rejected,
    failed, or blocked payment, or wants to know why a specific transaction did
    not go through. Supports listing multiple declines or explaining one
    specific decline in detail. Does NOT cover successful transactions or
    dispute/fraud requests.

    decline_type: "authentication" or "authorization" only.
    detail_mode: True for one specific decline's full detail, False for a list.
    """
    display_limit = limit if (limit is not None and limit > 0) else DECLINE_DISPLAY_LIMIT

    # Item 1: detail_mode is a deterministic pipeline decision ("full reason
    # only after narrowing to exactly one decline"), NOT the model's to make.
    # The pipeline writes its verdict to state; honour it and ignore whatever
    # the model happened to pass, so a merchant query matching many declines
    # can never render full detail for all of them.
    if tool_context is not None and "decline_detail_mode" in tool_context.state:
        detail_mode = bool(tool_context.state.get("decline_detail_mode"))

    # Item (decline redesign): decline_type and limit are ALSO deterministic
    # pipeline decisions, not the model's — the pipeline locks them so "only
    # that type is shown" and "N per type for a recency list" hold regardless of
    # what the model passed. Mirrors the decline_detail_mode override above,
    # which is unconditional — decline_type must be too.
    #
    # Bug fixed here: `if _dt_lock:` (truthy-only) let a generic browse turn
    # ("show my declines", decline_type_lock deliberately None = "no type
    # constraint, show both groups") fall through to whatever decline_type
    # the MODEL itself decided to pass — observed live as the model inventing
    # an invalid decline_type value and the tool call hard-failing with
    # "Decline type must be 'authentication' or 'authorization'." on a query
    # that should never even reach that validation path. A lock of None is
    # itself a deterministic pipeline decision ("unconstrained"), not "no
    # opinion" — so it must overwrite the model's arg exactly like a real
    # lock value does, not be treated as absent.
    if tool_context is not None and "decline_type_lock" in tool_context.state:
        decline_type = tool_context.state.get("decline_type_lock")
    if tool_context is not None:
        _lim_lock = tool_context.state.get("decline_limit_lock")
        if _lim_lock:
            limit = _lim_lock
            display_limit = _lim_lock
    # ── L3 cache check ────────────────────────────────────────────────────────
    _cache_filters = {
        "start_date": start_date, "end_date": end_date, "merchant": merchant,
        "amount": amount, "decline_type": decline_type, "detail_mode": detail_mode,
        "limit": display_limit,
    }
    _cached = get_sql("decline_summary_tool", _cache_filters)
    if _cached is not None:
        if tool_context is not None:
            combined = _normalize_for_selection(
                _cached.get("authentication_declines", [])
                + _cached.get("authorization_declines", [])
            )
            tool_context.state["last_transaction_results"] = combined
        return _cached

    try:
        if (
            start_date is None
            and end_date is None
            and merchant is None
            and amount is None
            and decline_type is None
        ):
            latest = get_latest_decline_date()
            end_date = latest.isoformat()
            start_date = (latest - timedelta(days=30)).isoformat()

        validate_inputs(
            start_date,
            end_date,
            merchant,
            amount,
            decline_type,
        )

        conditions, params = build_conditions(
            start_date,
            end_date,
            merchant,
            amount,
        )

        authentication_declines = []
        authorization_declines = []
        auth_total = 0
        authz_total = 0

        if decline_type in (None, "authentication"):

            authentication_declines, auth_total = fetch_declines(
                "authentication_declines",
                conditions,
                params,
                limit=display_limit,
            )
        if decline_type in (None, "authorization"):

            authorization_declines, authz_total = fetch_declines(
                "authorization_declines",
                conditions,
                params,
                limit=display_limit,
            )

        real_total = auth_total + authz_total
        displayed_count = len(authentication_declines) + len(authorization_declines)

        if tool_context is not None:
            # Full records (with reason/recommendation) always go into state
            # so a later detail_mode=True lookup or transaction_selector
            # match has the complete data available.
            combined = _normalize_for_selection(
                authentication_declines + authorization_declines
            )
            tool_context.state["last_transaction_results"] = combined

        # LIST MODE strips reason/recommendation/decline_code/category so
        # Gemini doesn't surface them until the customer asks about a
        # specific decline. DETAIL MODE returns everything.
        if detail_mode:
            display_auth = authentication_declines
            display_authz = authorization_declines
        else:
            display_auth = [
                _strip_detail_fields(r, "Authentication") for r in authentication_declines
            ]
            display_authz = [
                _strip_detail_fields(r, "Authorization") for r in authorization_declines
            ]

        result = {
            "status": "success",
            "detail_mode": detail_mode,
            "authentication_declines": display_auth,
            "authorization_declines": display_authz,
            "total_count": real_total,
            "displayed_count": displayed_count,
        }

        if real_total > displayed_count:
            result["truncated"] = True
            result["truncation_message"] = (
                f"Showing {displayed_count} of {real_total} declined transactions. "
                "Refine your search with a merchant name, date range, or decline type "
                "for more specific results."
            )

        # ── L3 cache write ────────────────────────────────────────────────
        set_sql("decline_summary_tool", _cache_filters, result)
        return result

    except ToolValidationError as error:
        return {
            "status": "validation_error",
            "code": error.code,
            "message": error.message,
        }

    except Exception:
        import logging
        logging.getLogger(__name__).exception(
            "decline_summary_tool failed unexpectedly"
        )
        return {
            "status": "error",
            "message": "Unable to retrieve decline details right now. Please try again.",
        }


# ── Formatter declaration (static, per-tool) ──────────────────────────────
# Both list and detail mode are fully templatable (decline_code -> friendly
# reason + verbatim recommendation), so no second model call is needed.
from formatters.decline_formatter import format_decline_response  # noqa: E402

decline_summary_tool.formatter = "template"
decline_summary_tool.format_response = format_decline_response