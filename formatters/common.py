"""
formatters/common.py — shared primitives for deterministic reply rendering.

These reproduce, in Python, the formatting rules that previously lived in the
prompt (base_prompt TABLE/FORMATTING sections + the per-intent RESPONSE
RULES): currency as ₹X,XXX.XX, dates as DD Mon YYYY, and the
Dr->Debit / Cr->Credit / Refund type mapping. Keeping them in one place keeps
every formatter byte-for-byte consistent with what the model used to emit.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any


def fmt_amount(value: Any) -> str:
    """₹X,XXX.XX with thousands separators and exactly two decimals."""
    try:
        return f"₹{float(value):,.2f}"
    except (TypeError, ValueError):
        return "₹0.00"


def fmt_date(value: Any) -> str:
    """ISO (YYYY-MM-DD) or date/datetime -> 'DD Mon YYYY' (e.g. 04 Jun 2026).

    Anything unparseable is returned as-is, so a stray value never crashes a
    reply — it just isn't reformatted.
    """
    if value is None:
        return ""
    if isinstance(value, (date, datetime)):
        return value.strftime("%d %b %Y")
    text = str(value)
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(text[: len(fmt) + 2], fmt).strftime("%d %b %Y")
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text).strftime("%d %b %Y")
    except ValueError:
        return text


# Dr -> Debit, Cr -> Credit / Refund (exactly the prompt's mapping).
_TYPE_LABELS = {
    "Dr": "Debit",
    "Cr": "Credit / Refund",
}


def fmt_type(value: Any) -> str:
    return _TYPE_LABELS.get(str(value), str(value) if value is not None else "")


def is_credit(transaction_type: Any) -> bool:
    return str(transaction_type) == "Cr"
