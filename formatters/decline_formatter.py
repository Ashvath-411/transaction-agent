"""
formatters/decline_formatter.py — renders decline_summary_tool output for
BOTH list mode and detail mode. Ports prompts/decline_prompt.txt.

Item 6: DECLINE_CODE_REASON maps each of the 13 rows in
data/decline_code_mapping.csv to a fixed, customer-friendly sentence, so raw
decline codes / ACS status are never surfaced. The `recommendation` field is
presented close to verbatim from the tool result (it originates from the same
CSV, seeded into the DB), rather than being paraphrased by a model.
"""

from __future__ import annotations

from typing import Any, Optional

from formatters.common import fmt_amount, fmt_date


ZERO_RESULTS = "No declined transactions were found matching the details provided."


# decline_code -> plain-language reason. One entry per row of
# data/decline_code_mapping.csv. Codes R1-R5 are authentication-side
# (3D Secure / OTP); numeric codes are authorization-side. Phrasing follows
# the prompt's AUTHENTICATION/AUTHORIZATION "plain terms" guidance.
DECLINE_CODE_REASON = {
    # Authentication (3D Secure / OTP)
    "R1": "The one-time password (OTP) wasn't entered correctly.",
    "R2": "The authentication step timed out before it completed.",
    "R3": "The authentication service was temporarily unavailable.",
    "R4": "The authentication step wasn't completed.",
    "R5": "The 3D Secure authentication was rejected.",
    # Authorization
    "05": "The transaction was declined by the card issuer.",
    "51": "Your available credit limit was exceeded.",
    "57": "This type of transaction isn't enabled on the card.",
    "54": "The card has expired.",
    "91": "The card issuer was temporarily unavailable.",
    "62": "The card has a restriction that blocked this transaction.",
    "65": "A transaction frequency (velocity) limit was reached.",
    "14": "The card number entered was invalid.",
}


def _friendly_reason(record: dict) -> str:
    """Plain-language reason for a decline, never exposing the raw code."""
    code = str(record.get("decline_code") or "").strip()
    if code in DECLINE_CODE_REASON:
        return DECLINE_CODE_REASON[code]
    # Fall back to the human-readable reason/category the DB already carries,
    # never the raw code.
    return record.get("decline_reason") or record.get("category") or "This transaction was declined."


def _list_table(records: list[dict], type_label: str) -> list[str]:
    lines = [
        f"### {type_label} Declines",
        "",
        "| Date | Merchant | Type | Amount | Status |",
        "|---|---|---|---|---|",
    ]
    for r in records:
        lines.append(
            f"| {fmt_date(r.get('decline_date') or r.get('transaction_date'))} "
            f"| {r.get('merchant') or r.get('transaction_description') or 'Unknown'} "
            f"| {r.get('type', type_label)} "
            f"| {fmt_amount(r.get('amount'))} "
            f"| {r.get('status', 'Declined')} |"
        )
    return lines


def _detail_block(records: list[dict], type_label: str) -> list[str]:
    lines = [f"### {type_label} Declines", ""]
    for r in records:
        lines.append(
            f"{fmt_date(r.get('decline_date') or r.get('transaction_date'))} · "
            f"{r.get('merchant') or r.get('transaction_description') or 'Unknown'} · "
            f"{fmt_amount(r.get('amount'))}"
        )
        lines.append(f"Reason: {_friendly_reason(r)}")
        recommendation = r.get("recommendation")
        if recommendation:
            lines.append(f"Recommendation: {recommendation}")
        lines.append("")
    return lines


def format_decline_response(result: dict, tool_context: Any = None) -> Optional[str]:
    if not isinstance(result, dict):
        return None

    status = result.get("status")
    if status in ("validation_error", "error"):
        return result.get("message")
    if status != "success":
        return None

    if result.get("total_count", 0) == 0:
        return ZERO_RESULTS

    auth = result.get("authentication_declines") or []
    authz = result.get("authorization_declines") or []
    detail_mode = bool(result.get("detail_mode"))

    sections: list[str] = []
    render = _detail_block if detail_mode else _list_table

    if auth:
        sections.extend(render(auth, "Authentication"))
        if not detail_mode:
            sections.append("")
    if authz:
        sections.extend(render(authz, "Authorization"))
        if not detail_mode:
            sections.append("")

    if result.get("truncated") and result.get("truncation_message"):
        sections.append(result["truncation_message"])

    return "\n".join(sections).rstrip()
