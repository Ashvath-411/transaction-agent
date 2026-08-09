"""
conversation_state.py
----------------------
Named, mutually-exclusive conversational flow-control states for the
pipeline's narrowing/confirmation loops (dispute selection, decline
selection, dispute yes/no confirmation), plus the single shared transition
function every state change routes through.

Why this exists: before this module, agents/pipeline.py set
pending_intent / awaiting_selection / awaiting_dispute_confirmation /
dispute_context / candidate_transactions ad hoc at ~10 different call
sites, each hand-rolling which fields to clear. One site (the decline
LIST->DETAIL transition) forgot to keep the flow armed, which silently
dropped the conversation out of the decline flow the instant a single
decline was narrowed to -- the next bare/ambiguous follow-up ("first
one?") then fell through to a fresh, unreliable intent reclassification
instead of resolving against the still-valid candidate list. See
DECISIONS.md's Task 1 entry and tests/test_state_machine_transitions.py.

Deliberately scoped to FLOW-CONTROL fields only -- the ones that decide
what a bare/ambiguous follow-up resolves against next turn. Per-turn
render payload (selected_transaction, last_transaction_results,
decline_detail_mode/decline_type_lock/decline_limit_lock,
composed_system_prompt, current_intent, pipeline_result) is set
independently by callers and is NOT part of this state machine -- those
values exist within a state (e.g. AWAITING_DECLINE_SELECTION can carry
many different last_transaction_results across turns) rather than
defining which state the conversation is in.
"""
from __future__ import annotations

from enum import Enum


class ConversationState(str, Enum):
    IDLE = "idle"
    AWAITING_DECLINE_SELECTION = "awaiting_decline_selection"
    AWAITING_DISPUTE_SELECTION = "awaiting_dispute_selection"
    AWAITING_DISPUTE_CONFIRMATION = "awaiting_dispute_confirmation"


# The full set of flow-control fields, and each state's values for them.
# transition() writes EVERY one of these keys on every call (never a subset)
# so a field belonging to a state we're leaving can never survive into the
# next state by accident -- the exact bug class this module exists to close.
_STATE_FIELDS: dict[ConversationState, dict] = {
    ConversationState.IDLE: {
        "pending_intent": None,
        "awaiting_selection": False,
        "candidate_transactions": [],
        "awaiting_dispute_confirmation": False,
        "dispute_context": None,
    },
    ConversationState.AWAITING_DECLINE_SELECTION: {
        "pending_intent": "decline",
        "awaiting_selection": True,
        "candidate_transactions": [],
        "awaiting_dispute_confirmation": False,
        "dispute_context": None,
    },
    ConversationState.AWAITING_DISPUTE_SELECTION: {
        "pending_intent": "dispute",
        "awaiting_selection": True,
        "candidate_transactions": [],
        "awaiting_dispute_confirmation": False,
        "dispute_context": None,
    },
    ConversationState.AWAITING_DISPUTE_CONFIRMATION: {
        "pending_intent": None,
        "awaiting_selection": False,
        "candidate_transactions": [],
        "awaiting_dispute_confirmation": True,
        # dispute_context has no sensible default here -- every call site
        # transitioning INTO this state must supply it via an override.
        "dispute_context": None,
    },
}


def transition(tool_context, state: ConversationState, **overrides) -> None:
    """
    The one shared entry point for changing the conversation's flow-control
    state. Writes tool_context.state["conversation_state"] plus every
    flow-control field (clearing fields that belong to states other than
    `state`), then applies any turn-specific overrides on top (e.g. the
    concrete dispute_context payload when entering
    AWAITING_DISPUTE_CONFIRMATION).
    """
    fields = dict(_STATE_FIELDS[state])
    fields.update(overrides)
    tool_context.state["conversation_state"] = state.value
    for key, val in fields.items():
        tool_context.state[key] = val
