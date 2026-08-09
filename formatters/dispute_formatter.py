"""
formatters/dispute_formatter.py — renders the dispute OPENING turn
(get_auth_trans_details output). Ports Steps 1-2 of prompts/dispute_prompt.txt:

  Step 1  Acknowledge which transaction is being looked into.
  Step 2  Present merchant / city / category (or the not-found message) and
          ask the single yes/no question "Do you recognise this transaction?".

Step 3 (interpreting the customer's reply) is NOT handled here — it is a
separate later turn that genuinely needs language understanding, and is
scoped as a follow-up (a RAG-style reply classifier). get_auth_trans_details
is only ever invoked on the opening turn, so declaring it "template" is safe.
"""

from __future__ import annotations

from typing import Any, Optional

from formatters.common import fmt_amount, fmt_date


def _selected_transaction(tool_context: Any) -> Optional[dict]:
    """The record being disputed, as the pipeline resolved it this turn.

    run_pre_pipeline exposes it on pipeline_result.selected_transaction with
    transaction_date / merchant / amount when a specific record was resolved;
    single-turn 'dispute my amazon charge' (no resolved record) yields None.
    """
    if tool_context is None:
        return None
    state = getattr(tool_context, "state", None)
    if state is None:
        return None
    pipeline_result = state.get("pipeline_result") or {}
    return pipeline_result.get("selected_transaction")


def format_dispute_opening(result: dict, tool_context: Any = None) -> Optional[str]:
    if not isinstance(result, dict):
        return None

    # Step-3 reply turn: if the model re-calls get_auth_trans_details while the
    # customer is answering the confirmation question, do NOT re-template Steps
    # 1-2 (that caused the opening message to repeat). Return None so the model
    # formats its own Step-3 response instead. (P2)
    state = getattr(tool_context, "state", None)
    if state is not None and state.get("dispute_step3_active"):
        return None

    status = result.get("status")
    if status in ("validation_error", "error"):
        return result.get("message")
    if status != "success":
        return None

    merchant_name = result.get("merchant_name") or "this"
    selected = _selected_transaction(tool_context)

    # ── Step 1 — acknowledge the transaction ──────────────────────────────
    if selected and selected.get("amount") is not None and selected.get("transaction_date"):
        step1 = (
            f"I'll look into that {fmt_amount(selected.get('amount'))} "
            f"{merchant_name} charge from {fmt_date(selected.get('transaction_date'))}."
        )
    else:
        step1 = f"I'll look into that {merchant_name} charge."

    lines = [step1, ""]

    # ── Step 2 — present what we know, then ask ───────────────────────────
    if result.get("found"):
        lines.append(f"Merchant: {result.get('merchant_name')}")
        lines.append(f"City: {result.get('merchant_city')}")
        lines.append(f"Category: {result.get('merchant_category')}")
        lines.append("")
        lines.append("Do you recognise this transaction?")
    else:
        lines.append(
            "I wasn't able to find additional details for this merchant in our records."
        )
        lines.append("")
        lines.append("Do you recognise this transaction?")

    return "\n".join(lines)
