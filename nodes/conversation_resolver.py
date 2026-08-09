from google.adk.tools import ToolContext

from extractors.merchant_resolver import resolve_merchant


def conversation_resolver(
    query: str,
    filters,
    tool_context: ToolContext,
    intent: str = "",
):
    """
    Resolve conversational references using ADK session state.

    Returns:
        filters
    """

    selected_transaction = tool_context.state.get(
        "selected_transaction"
    )

    awaiting_selection = tool_context.state.get(
        "awaiting_selection",
        False,
    )

    # ------------------------------------
    # Existing workflow in progress
    # ------------------------------------

    if awaiting_selection:

        return filters

    # ------------------------------------
    # Carry selected_transaction merchant forward — dispute intent only.
    #
    # Bug 4 fix: for inquire and decline intents, never auto-fill merchant
    # from selected_transaction. The user's explicit query should drive the
    # merchant filter for those flows. Carrying it forward caused "show my
    # transactions in the past month" to be incorrectly scoped to whatever
    # merchant was selected in a prior dispute flow.
    #
    # Bug 3 fix: raw transaction_description values look like "AJIO MUMBAI"
    # or "AMAZON PAY BANGALORE" — uppercase with a city suffix. Passed
    # straight through, this never matches the canonical merchant_details
    # row ("Ajio", "Amazon Pay") via the SQL LIKE clause. Clean it through
    # resolve_merchant() before it becomes a filter, same as the pipeline
    # does elsewhere.
    # ------------------------------------

    if (
        intent == "dispute"
        and filters.merchant is None
        and selected_transaction
    ):

        raw_desc = selected_transaction.get(
            "transaction_description"
        ) or selected_transaction.get("merchant")

        filters.merchant = resolve_merchant(raw_desc)

    return filters