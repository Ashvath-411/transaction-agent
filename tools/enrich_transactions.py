from datetime import datetime, date
from typing import Optional, Any
from db.db import get_connection
from utils.json_serializer import make_json_safe
from errors.exceptions import ToolValidationError
from extractors.schema import coerce_list_field, FilterClause
from google.adk.tools import ToolContext
from cache.redis_cache import get_sql, set_sql

MAX_DATE_RANGE_DAYS = 366  # one full year — matches DB history

VALID_TRANSACTION_TYPES = {
    "Dr",
    "Cr",
}

VALID_SORT_FIELDS = {
    "transaction_date",
    "amount",
}

SORT_FIELD_REMAP = {
    "merchant": "transaction_date",
    "category": "transaction_date",
}

VALID_SORT_ORDERS = {
    "ASC",
    "DESC",
}


def _validate_amount_bounds(
    min_amount: Optional[float], max_amount: Optional[float],
) -> None:
    """Shared amount-bound checks (negative / inverted range), used both for
    the flat min_amount/max_amount args AND for each clause's own bounds
    (Task 3 fix: clause-level bounds used to reach build_query completely
    unvalidated -- a clause with min_amount > max_amount, or a negative
    bound, silently produced a query matching zero/wrong rows instead of
    the same clean ToolValidationError the flat path already raised for the
    identical bad input. See tests/test_enrich_transactions_clauses.py)."""
    if min_amount is not None and min_amount < 0:
        raise ToolValidationError(
            code="INVALID_MIN_AMOUNT",
            message="Minimum amount cannot be negative.",
        )

    if max_amount is not None and max_amount < 0:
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


def validate_inputs(
    start_date: Optional[str],
    end_date: Optional[str],
    transaction_type: Optional[str],
    min_amount: Optional[float],
    max_amount: Optional[float],
    limit: Optional[int],
    sort_by: str,
    sort_order: str,
) -> None:
    """
    Validate all user inputs before querying the database.
    Handles None dates gracefully (pipeline guarantees they are set for inquire
    intent, but defensively guard here anyway).
    """
    if start_date is not None and end_date is not None:
        try:
            start = datetime.strptime(start_date, "%Y-%m-%d")
            end = datetime.strptime(end_date, "%Y-%m-%d")
        except (ValueError, TypeError):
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
                    f"You can search transactions for a maximum of "
                    f"{MAX_DATE_RANGE_DAYS} days at a time."
                ),
            )

    _validate_amount_bounds(min_amount, max_amount)

    if limit is not None and limit <= 0:
        raise ToolValidationError(
            code="INVALID_LIMIT",
            message="Limit must be greater than zero.",
        )

    if (
        transaction_type is not None
        and transaction_type not in VALID_TRANSACTION_TYPES
    ):
        raise ToolValidationError(
            code="INVALID_TRANSACTION_TYPE",
            message="Invalid transaction type.",
        )

    # sort_by is remapped before this call, so only "transaction_date"/"amount" arrive here.
    if sort_by not in VALID_SORT_FIELDS:
        raise ToolValidationError(
            code="INVALID_SORT_FIELD",
            message="Invalid sort field.",
        )

    if sort_order not in VALID_SORT_ORDERS:
        raise ToolValidationError(
            code="INVALID_SORT_ORDER",
            message="Invalid sort order.",
        )


def _build_clause_group(clauses: list[FilterClause]) -> tuple[str, list[Any]]:
    """One OR-of-AND-groups condition, one AND-group per clause, each scoped
    to its own merchant/date/amount (KI-2: "swiggy from feb 2026 and amazon
    above 10000" must not let one merchant's date leak onto the other's
    amount). A clause with no fields set is skipped (contributes nothing)."""
    group_clauses = []
    params: list[Any] = []
    for clause in clauses:
        sub_conditions = []
        if clause.merchant:
            sub_conditions.append("LOWER(transaction_description) LIKE %s")
            params.append(f"%{clause.merchant.lower()}%")
        if clause.start_date is not None and clause.end_date is not None:
            sub_conditions.append("transaction_date BETWEEN %s AND %s")
            params.extend([clause.start_date, clause.end_date])
        if clause.min_amount is not None:
            sub_conditions.append("amount >= %s")
            params.append(clause.min_amount)
        if clause.max_amount is not None:
            sub_conditions.append("amount <= %s")
            params.append(clause.max_amount)
        if sub_conditions:
            group_clauses.append("(" + " AND ".join(sub_conditions) + ")")
    if not group_clauses:
        return "", params
    return "(" + " OR ".join(group_clauses) + ")", params


def build_query(
    start_date: Optional[str],
    end_date: Optional[str],
    merchant: Optional[str],
    category: Optional[list[str]],
    transaction_type: Optional[str],
    min_amount: Optional[float],
    max_amount: Optional[float],
    sort_by: str,
    sort_order: str,
    limit: Optional[int],
    merchants: Optional[list[str]] = None,
    exclude_merchants: Optional[list[str]] = None,
    exclude_categories: Optional[list[str]] = None,
    clauses: Optional[list[FilterClause]] = None,
) -> tuple[str, list[Any]]:
    """
    Build the SQL query and parameters for transaction retrieval.
    """
    conditions = []
    params = []

    if clauses:
        # Per-clause scoping supersedes the flat merchant/date/amount fields
        # below for THIS query (a clause-carrying response has nothing
        # meaningful in the flat fields — see FilterClause's docstring).
        # category/transaction_type/exclusions still apply query-wide on top.
        clause_sql, clause_params = _build_clause_group(clauses)
        if clause_sql:
            conditions.append(clause_sql)
            params.extend(clause_params)
    else:
        if start_date is not None and end_date is not None:
            conditions.append("transaction_date BETWEEN %s AND %s")
            params.extend([start_date, end_date])

        # Defensive: a model backend may send merchant=[...] under the singular
        # key instead of using `merchants` (confirmed live, Qwen). Route it
        # through the SAME multi-merchant path below rather than crashing on
        # merchant.lower(). Any other non-str/list type is rejected cleanly.
        if isinstance(merchant, list):
            merchants = list(merchants or []) + [
                str(m).strip() for m in merchant if m is not None and str(m).strip()
            ]
            merchant = None
        elif merchant is not None and not isinstance(merchant, str):
            raise ToolValidationError(
                code="INVALID_MERCHANT_TYPE",
                message=(
                    f"merchant must be a string or list of strings, got: "
                    f"{type(merchant).__name__}"
                ),
            )

        if merchant:
            conditions.append("LOWER(transaction_description) LIKE %s")
            params.append(f"%{merchant.lower()}%")

        if merchants:
            # Multi-merchant inquiry ("swiggy and amazon"): OR-of-LIKEs so all named
            # merchants come back in one combined result set, exactly like the
            # multi-category clause below. transaction_description carries a city
            # suffix, so LIKE (not equality) is what matches.
            merchant_clauses = []
            for m in merchants:
                if not m:
                    continue
                merchant_clauses.append("LOWER(transaction_description) LIKE %s")
                params.append(f"%{m.lower()}%")
            if merchant_clauses:
                conditions.append("(" + " OR ".join(merchant_clauses) + ")")

        if min_amount is not None:
            conditions.append("amount >= %s")
            params.append(min_amount)

        if max_amount is not None:
            conditions.append("amount <= %s")
            params.append(max_amount)

    if category:
        # category is now a list (e.g. ["Food & Dining", "Travel & Hotels"]).
        # Build an OR-of-LIKEs so "food and travel" matches both categories
        # in a single query instead of only ever matching one literal string.
        category_clauses = []
        for cat in category:
            category_clauses.append("LOWER(merchant_category) LIKE %s")
            params.append(f"%{cat.lower()}%")
        conditions.append("(" + " OR ".join(category_clauses) + ")")

    if exclude_merchants:
        exclude_clauses = []
        for m in exclude_merchants:
            if not m:
                continue
            exclude_clauses.append("LOWER(transaction_description) LIKE %s")
            params.append(f"%{m.lower()}%")
        if exclude_clauses:
            conditions.append("NOT (" + " OR ".join(exclude_clauses) + ")")

    if exclude_categories:
        exclude_cat_clauses = []
        for cat in exclude_categories:
            exclude_cat_clauses.append("LOWER(merchant_category) LIKE %s")
            params.append(f"%{cat.lower()}%")
        if exclude_cat_clauses:
            conditions.append("NOT (" + " OR ".join(exclude_cat_clauses) + ")")

    if transaction_type:
        conditions.append("transaction_type = %s")
        params.append(transaction_type)

    query = """
        SELECT
            transaction_date,
            transaction_description,
            merchant_category,
            amount,
            transaction_type,
            posting_date
        FROM successful_transactions
    """

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    query += f" ORDER BY {sort_by} {sort_order}"

    if limit is not None:
        query += " LIMIT %s"
        params.append(limit)

    return query, params


DISPLAY_CAP = 15  # Max transactions shown per response — only for vague queries

# Fields shown to the customer. merchant_category and posting_date are kept
# in tool_context.state["last_transaction_results"] (needed by no current
# consumer, but preserved for parity with the DB row) and stripped here
# so the model can't surface them as extra table columns.
_DISPLAY_FIELDS = frozenset({
    "transaction_date", "transaction_description", "transaction_type", "amount",
})


def _strip_display_fields(record: dict) -> dict:
    return {k: v for k, v in record.items() if k in _DISPLAY_FIELDS}


def get_db_max_transaction_date() -> Optional[date]:
    """
    Return the most recent transaction_date present in the DB.

    The seed data has a fixed end date, so "today" (real wall-clock date)
    can drift past the last date the DB actually has data for. Used to
    detect "future" date ranges relative to the data (Bug 1).
    """
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT MAX(transaction_date) FROM successful_transactions")
        row = cursor.fetchone()
        return row[0] if row and row[0] else None
    finally:
        cursor.close()
        conn.close()


def fetch_transactions_internal(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    merchant: Optional[str] = None,
    category: Optional[list[str]] = None,
    transaction_type: Optional[str] = None,
    min_amount: Optional[float] = None,
    max_amount: Optional[float] = None,
    sort_by: str = "transaction_date",
    sort_order: str = "DESC",
    limit: Optional[int] = 50,
    merchants: Optional[list[str]] = None,
    exclude_merchants: Optional[list[str]] = None,
    exclude_categories: Optional[list[str]] = None,
    clauses: Optional[list[FilterClause]] = None,
) -> list[dict]:
    """
    Direct Python call for pipeline use — bypasses the ADK tool wrapper and
    the display cap entirely. Used for dispute cold-start / DB fallback
    lookups (Bug 4, Bug 5) where the pipeline itself needs raw rows to
    reason over, not a customer-facing formatted response.
    """
    sort_by = SORT_FIELD_REMAP.get(sort_by, sort_by)
    query, params = build_query(
        start_date, end_date, merchant, category, transaction_type,
        min_amount, max_amount, sort_by, sort_order, limit,
        merchants=merchants, exclude_merchants=exclude_merchants,
        exclude_categories=exclude_categories, clauses=clauses,
    )
    return execute_query(query, params)


def execute_query(
    query: str,
    params: list[Any],
) -> list[dict]:
    """
    Execute the SQL query and return the results.
    """
    conn = get_connection()
    cursor = conn.cursor()

    try:
        cursor.execute(query, params)
        rows = cursor.fetchall()
        columns = [description[0] for description in cursor.description]
        return [make_json_safe(dict(zip(columns, row))) for row in rows]
    finally:
        cursor.close()
        conn.close()


def execute_count_query(
    query: str,
    params: list[Any],
) -> int:
    """
    Execute a COUNT version of the query to get the real total without
    fetching all rows.
    """
    count_query = f"SELECT COUNT(*) FROM ({query}) AS _count_subquery"
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(count_query, params)
        row = cursor.fetchone()
        return row[0] if row else 0
    finally:
        cursor.close()
        conn.close()


def enrich_transactions(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    merchant: Optional[str] = None,
    category: Optional[list[str]] = None,
    transaction_type: Optional[str] = None,
    min_amount: Optional[float] = None,
    max_amount: Optional[float] = None,
    sort_by: str = "transaction_date",
    sort_order: str = "DESC",
    limit: Optional[int] = None,
    is_specific_query: bool = False,
    merchants: Optional[list[str]] = None,
    exclude_merchants: Optional[list[str]] = None,
    exclude_categories: Optional[list[str]] = None,
    clauses: Optional[list[dict]] = None,
    tool_context: ToolContext = None,
) -> dict:
    """
    Retrieve and filter the customer's successful (non-declined) card transactions.

    Use this for anything about transaction history: viewing past purchases,
    searching by merchant, category, date range, amount range, or transaction
    type (debit/credit), or summarizing spend/refunds over a period. Returns a
    list of matching transactions plus totals. Does NOT cover declined/failed
    transactions or dispute requests.

    exclude_merchants/exclude_categories: pass these for NOT-X exclusion
    (e.g. "not from amazon").

    clauses (KI-2: multi-merchant query where each merchant has its OWN
    date/amount scope, e.g. "amazon above 10000 and swiggy from june 2025").
    Each item is `{merchant, start_date, end_date, min_amount, max_amount}`;
    pass this INSTEAD OF merchant/merchants/start_date/end_date/min_amount/
    max_amount.

    is_specific_query: set True when the customer gave a specific filter
    (date/merchant/category/amount/count) so ALL matches are shown, not just
    a capped preview. Set False only for vague, open-ended requests.
    """
    # ── Defensive default restoration for explicit-null sort args ─────────────
    # sort_by/sort_order have Python defaults, but a model backend that emits
    # an explicit null for every unset param (observed live, Qwen) overrides
    # the default with literal None instead of omitting the arg — validate_inputs
    # then rejects None as "Invalid sort field." even though nothing was
    # actually wrong. Restore the intended default in that case only.
    if sort_by is None:
        sort_by = "transaction_date"
    if sort_order is None:
        sort_order = "DESC"

    # ── Defensive coercion of stringified list-typed args ─────────────────────
    # A model backend may pass category / merchants as a stringified Python-repr
    # list (e.g. "['Food & Dining']") instead of a real list; left alone that
    # silently voids the filter. Coerce here — before the cache key is built so
    # keys stay consistent — and surface a malformed value as a validation_error
    # rather than a wrong result. Scoped to exactly the list-typed fields.
    try:
        category = coerce_list_field(category, "category")
        merchants = coerce_list_field(merchants, "merchants")
        exclude_merchants = coerce_list_field(exclude_merchants, "exclude_merchants")
        exclude_categories = coerce_list_field(exclude_categories, "exclude_categories")
    except ToolValidationError as error:
        return {
            "status": "validation_error",
            "code": error.code,
            "message": error.message,
        }

    # `clauses` arrives as plain dicts (ADK function-calling can't emit a
    # FilterClause dataclass) — convert to the dataclass build_query expects.
    # A clause-carrying query is definitionally specific (explicit per-merchant
    # scope), so it always gets the uncapped display path below.
    clause_objs: Optional[list[FilterClause]] = None
    if clauses:
        try:
            clause_objs = [
                FilterClause(
                    merchant=c.get("merchant"),
                    start_date=c.get("start_date"),
                    end_date=c.get("end_date"),
                    min_amount=c.get("min_amount"),
                    max_amount=c.get("max_amount"),
                )
                for c in clauses
            ]
        except AttributeError:
            return {
                "status": "validation_error",
                "code": "INVALID_CLAUSES_ARG",
                "message": f"Each clause must be an object, got: {clauses!r}",
            }
        is_specific_query = True

        # Task 3 fix: each clause's own min/max bounds must pass the SAME
        # negative/inverted-range checks the flat min_amount/max_amount args
        # get below -- previously clause bounds went straight to build_query
        # unvalidated, so a bad clause (e.g. min > max from a parsing quirk)
        # silently produced zero/wrong rows instead of a clear error.
        try:
            for clause in clause_objs:
                _validate_amount_bounds(clause.min_amount, clause.max_amount)
        except ToolValidationError as error:
            return {
                "status": "validation_error",
                "code": error.code,
                "message": error.message,
            }

    # ── L3 cache check ────────────────────────────────────────────────────────
    _cache_filters = {
        "start_date": start_date, "end_date": end_date, "merchant": merchant,
        "merchants": merchants,
        "category": category, "transaction_type": transaction_type,
        "min_amount": min_amount, "max_amount": max_amount,
        "exclude_merchants": exclude_merchants, "exclude_categories": exclude_categories,
        "sort_by": sort_by, "sort_order": sort_order, "limit": limit,
        "is_specific_query": is_specific_query,
        "clauses": clauses,
    }
    _cached = get_sql("enrich_transactions", _cache_filters)
    if _cached is not None:
        if tool_context is not None:
            tool_context.state["last_transaction_results"] = _cached.get("transactions", [])
        return _cached

    try:
        # Remap unsortable field names before validation
        sort_by = SORT_FIELD_REMAP.get(sort_by, sort_by)

        validate_inputs(
            start_date,
            end_date,
            transaction_type,
            min_amount,
            max_amount,
            limit,
            sort_by,
            sort_order,
        )
        query, params = build_query(
            start_date,
            end_date,
            merchant,
            category,
            transaction_type,
            min_amount,
            max_amount,
            sort_by,
            sort_order,
            limit,
            merchants=merchants,
            exclude_merchants=exclude_merchants,
            exclude_categories=exclude_categories,
            clauses=clause_objs,
        )
        # Get real total first via COUNT (doesn't fetch all rows)
        total_count = execute_count_query(query, params)

        # Bug 1: "this month" / any date range that is entirely after the
        # DB's most recent data returns zero rows even though the pipeline
        # correctly resolved the date. Detect this and tell the customer
        # about it instead of silently returning "no matching transactions".
        if (
            total_count == 0
            and start_date is not None
            and end_date is not None
        ):
            db_max_date = get_db_max_transaction_date()
            if db_max_date is not None:
                try:
                    requested_start = datetime.strptime(start_date, "%Y-%m-%d").date()
                except (ValueError, TypeError):
                    requested_start = None
                if requested_start is not None and requested_start > db_max_date:
                    return {
                        "status": "future_date",
                        "count": 0,
                        "total_count": 0,
                        "truncated": False,
                        "transactions": [],
                        "db_max_date": db_max_date.isoformat(),
                    }

        # Bug 2: only cap the display slice for vague, open-ended queries.
        # When the customer was specific (explicit date range, merchant,
        # category, amount range, or count), show everything that matches.
        if is_specific_query:
            display_limit = limit  # None => no cap, return every matching row
        else:
            display_limit = min(limit, DISPLAY_CAP) if limit else DISPLAY_CAP

        query_limited, params_limited = build_query(
            start_date,
            end_date,
            merchant,
            category,
            transaction_type,
            min_amount,
            max_amount,
            sort_by,
            sort_order,
            display_limit,
            merchants=merchants,
            exclude_merchants=exclude_merchants,
            exclude_categories=exclude_categories,
            clauses=clause_objs,
        )
        transactions = execute_query(query_limited, params_limited)

        if tool_context is not None:
            tool_context.state["last_transaction_results"] = transactions

        truncated = (
            (total_count > display_limit)
            if display_limit is not None
            else False
        )

        _result = {
            "status": "success",
            "count": len(transactions),
            "total_count": total_count,
            "truncated": truncated,
            "transactions": [_strip_display_fields(t) for t in transactions],
        }
        if clause_objs:
            # Attribute each returned row back to the clause that matched it
            # (same substring test the SQL itself used), so the formatter can
            # render one clearly-labeled section per merchant instead of one
            # ambiguous combined table (KI-2).
            _result["clause_groups"] = [
                {
                    "merchant": c.merchant,
                    "transactions": [
                        _strip_display_fields(t) for t in transactions
                        if c.merchant and c.merchant.lower() in
                        (t.get("transaction_description") or "").lower()
                    ],
                }
                for c in clause_objs
            ]
        # ── L3 cache write ────────────────────────────────────────────────
        set_sql("enrich_transactions", _cache_filters, _result)
        return _result

    except ToolValidationError as error:
        return {
            "status": "validation_error",
            "code": error.code,
            "message": error.message,
        }

    except Exception:
        import logging
        logging.getLogger(__name__).exception(
            "enrich_transactions failed unexpectedly"
        )
        return {
            "status": "error",
            "message": "Unable to retrieve transactions right now. Please try again.",
        }


# ── Formatter declaration (static, per-tool) ──────────────────────────────
# enrich_transactions output has a known, enumerable shape, so its reply is
# rendered deterministically in Python (no second model call). See
# formatters/ and the after_tool_callback in agents/agent.py.
from formatters.transaction_formatter import format_enrich_response  # noqa: E402

enrich_transactions.formatter = "template"
enrich_transactions.format_response = format_enrich_response
