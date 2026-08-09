"""
formatters/transaction_formatter.py — renders enrich_transactions output.

Ports prompts/transaction_prompt.txt (TRANSACTION INQUIRY — RESPONSE RULES)
verbatim into Python: the Date|Merchant|Type|Amount table, the
spend/refund/net summary (shown when count > 1), and the exact zero-results,
future_date, and truncation strings. No model call needed for this path.
"""

from __future__ import annotations

from typing import Any, Optional

from formatters.common import fmt_amount, fmt_date, fmt_type, is_credit


ZERO_RESULTS = "No matching transactions were found for the period specified."


def _table(transactions: list[dict]) -> list[str]:
    lines = [
        "| Date | Merchant | Type | Amount |",
        "|---|---|---|---|",
    ]
    for txn in transactions:
        lines.append(
            f"| {fmt_date(txn.get('transaction_date'))} "
            f"| {txn.get('transaction_description') or txn.get('merchant') or 'Unknown'} "
            f"| {fmt_type(txn.get('transaction_type'))} "
            f"| {fmt_amount(txn.get('amount'))} |"
        )
    return lines


def render_transactions_table(transactions: list[dict]) -> str:
    """Public wrapper around the same Date|Merchant|Type|Amount table used
    for inquire results — for callers outside this module (e.g.
    agents/pipeline.py's dispute candidate-narrowing prompt) that need to
    show a set of candidate transactions to pick from in the identical
    format the customer already sees for inquire results, instead of a
    separately hand-rolled numbered list."""
    return "\n".join(_table(transactions))


def _summary(transactions: list[dict]) -> list[str]:
    spend = sum(
        float(t.get("amount") or 0) for t in transactions if not is_credit(t.get("transaction_type"))
    )
    refunds = sum(
        float(t.get("amount") or 0) for t in transactions if is_credit(t.get("transaction_type"))
    )
    net = spend - refunds
    return [
        "",
        f"Total spend:   {fmt_amount(spend)}",
        f"Total refunds: {fmt_amount(refunds)}",
        f"Net spend:     {fmt_amount(net)}",
    ]


def _format_clause_groups(clause_groups: list[dict]) -> list[str]:
    """One clearly-labeled section per merchant (KI-2) — each with its own
    table and its own spend/refund/net summary, so a combined multi-merchant
    reply never leaves it ambiguous which rows/totals belong to which
    merchant."""
    lines: list[str] = []
    for i, group in enumerate(clause_groups):
        txns = group.get("transactions") or []
        if i > 0:
            lines.append("")
        lines.append(f"**{group.get('merchant') or 'Unknown'} transactions:**")
        if not txns:
            lines.append(ZERO_RESULTS)
            continue
        lines.extend(_table(txns))
        if len(txns) > 1:
            lines.extend(_summary(txns))
    return lines


def format_enrich_response(result: dict, tool_context: Any = None) -> Optional[str]:
    """Render enrich_transactions output, or None if the shape is unknown
    (which lets the model format it as a fallback)."""
    if not isinstance(result, dict):
        return None

    status = result.get("status")

    if status == "future_date":
        db_max = fmt_date(result.get("db_max_date"))
        return (
            "No transactions were found for the period you asked about. "
            f"Your most recent transactions on file are from {db_max}. "
            "Would you like to see those instead?"
        )

    if status in ("validation_error", "error"):
        # Surface the tool's own message deterministically — still no model call.
        return result.get("message")

    if status != "success":
        return None

    transactions = result.get("transactions") or []
    count = result.get("count", len(transactions))
    clause_groups = result.get("clause_groups")

    if count == 0 and not clause_groups:
        return ZERO_RESULTS

    if clause_groups:
        lines = _format_clause_groups(clause_groups)
        # Combined total across all merchants, clearly labeled as combined
        # rather than left ambiguous against the per-section summaries above.
        if count > 1:
            lines.append("")
            lines.append("**Combined total:**")
            lines.extend(_summary(transactions))
    else:
        lines = _table(transactions)
        if count > 1:
            lines.extend(_summary(transactions))

    if result.get("truncated"):
        total = result.get("total_count", count)
        lines.append("")
        lines.append(
            f"Showing {count} of {total} transactions. Refine your search with a "
            "date range, merchant name, or category for more specific results."
        )

    return "\n".join(lines)
