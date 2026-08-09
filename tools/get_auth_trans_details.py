from typing import Any

from db.db import get_connection
from errors.exceptions import ToolValidationError
from cache.redis_cache import get_sql, set_sql


DISPUTE_URL = (
    "https://www.hdfc.bank.in/resources/"
    "forms-centre/forms-centre-personal/"
    "online-dispute-form"
)

def validate_inputs(
    merchant: str,
) -> None:
    if not merchant.strip():
        raise ToolValidationError(
            "INVALID_MERCHANT",
            message="Please specify the merchant name.",
        )

def build_query() -> str:
    return """
        SELECT
            merchant_name,
            merchant_city,
            merchant_category
        FROM merchant_details
        WHERE
            LOWER(merchant_name) LIKE %s
        LIMIT 1
    """

def execute_query(
    query: str,
    merchant: str,
) -> dict | None:
    conn = get_connection()
    cursor = conn.cursor()

    try:
        cursor.execute(
            query,
            (
                f"%{merchant.lower()}%",
            ),
        )

        row = cursor.fetchone()

        if row is None:
            return None

        columns = [
            description[0]
            for description in cursor.description
        ]

        return dict(
            zip(columns, row)
        )

    finally:
        cursor.close()
        conn.close()

def get_auth_trans_details(
    merchant: str,
) -> dict:
    """
    Look up merchant details for an unrecognized/disputed transaction.

    Use this when the customer says they do not recognize a charge, suspects
    fraud, or wants to dispute a transaction. Returns merchant enrichment
    details (name/city/category when found) and the official dispute form link
    used to file the dispute. Does NOT cover normal transaction history or
    declined-transaction explanations.

    Supported parameter:
    - merchant (required text signal from the disputed transaction)
    """
    # ── L3 cache check ────────────────────────────────────────────────────────
    # merchant_details is a static reference table — never updated mid-session.
    # Use a very long TTL here to avoid redundant DB lookups for the same merchant.
    _cache_filters = {"merchant": merchant.strip().lower()}
    _cached = get_sql("get_auth_trans_details", _cache_filters)
    if _cached is not None:
        return _cached

    try:
        validate_inputs(merchant)

        query = build_query()
        merchant_details = execute_query(query, merchant)

        if merchant_details is None:
            _result = {
                "status": "success",
                "merchant_name": merchant,
                "merchant_city": None,
                "merchant_category": None,
                "found": False,
                "dispute_available": True,
                "dispute_url": DISPUTE_URL,
            }
        else:
            _result = {
                "status": "success",
                "merchant_name": merchant_details["merchant_name"],
                "merchant_city": merchant_details["merchant_city"],
                "merchant_category": merchant_details["merchant_category"],
                "found": True,
                "dispute_available": True,
                "dispute_url": DISPUTE_URL,
            }

        # ── L3 cache write ────────────────────────────────────────────────
        # merchant_details is a static table; long TTL is safe.
        set_sql("get_auth_trans_details", _cache_filters, _result)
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
            "get_auth_trans_details failed unexpectedly"
        )
        return {
            "status": "error",
            "message": "Unable to look up merchant details right now. Please try again.",
        }


# ── Formatter declaration (static, per-tool) ──────────────────────────────
# The dispute OPENING turn (Steps 1-2: acknowledge + present merchant/city/
# category + ask) is fully templatable. This tool is only ever invoked on the
# opening turn, so "template" is unambiguous. Step-3 reply interpretation is a
# separate follow-up turn that needs a model and is not a call to this tool.
from formatters.dispute_formatter import format_dispute_opening  # noqa: E402

get_auth_trans_details.formatter = "template"
get_auth_trans_details.format_response = format_dispute_opening
