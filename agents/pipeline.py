import json
import os
import re
import uuid
from datetime import date, timedelta
from pathlib import Path
import logging
import time

log = logging.getLogger(__name__)

from google.adk.sessions.session import Session
from google.adk.sessions.state import State
from google.adk.tools import ToolContext

from errors.exceptions import ToolValidationError
from extractors.merchant_resolver import resolve_merchant
from nodes.conversation_resolver import conversation_resolver
from nodes.conversation_state import ConversationState, transition
from nodes.transaction_selector import transaction_selector, extract_date_signal, extract_month_signal
from nodes.intent_node import intent_node
from nodes.parameter_node import parameter_node
from tools.enrich_transactions import fetch_transactions_internal
from tools.decline_summary_tool import fetch_declines_internal
from tools.get_auth_trans_details import DISPUTE_URL

from tools.decline_summary_tool import get_latest_decline_date
from formatters.transaction_formatter import render_transactions_table


PROMPTS_DIR = Path("prompts")
INTENTS_DIR = PROMPTS_DIR / "intents"

BASE_PROMPT_PATH = PROMPTS_DIR / "base_prompt.txt"

# Shared verbatim across every "something went wrong, don't show the customer
# raw internals" site in this app (this module's own except-Exception below,
# api.py, main.py, and agents/agent.py's tool-call safety net) -- one string,
# not four independently-drifting copies.
GENERIC_APOLOGY_MESSAGE = (
    "We apologise for the inconvenience. Our systems are experiencing "
    "high traffic at the moment. Please try again in a few moments."
)

# Dispute Step-3 (the customer's yes/no answer to "do you recognise this
# transaction?") is deliberately a MODEL-formatted reply, not rendered
# deterministically in Python like every other reply in this app -- it
# genuinely needs language understanding of free-text answers. That means,
# unlike everywhere else DISPUTE_URL is used, nothing guarantees the model
# reproduces the URL byte-exact when it decides to share it: observed live,
# the model sometimes retypes it slightly wrong (e.g. drops the
# "forms-centre/" path segment), which a customer can't actually follow to
# file a dispute -- caught by tests/test_disputes.py's live safety suite.
# Repairs any HDFC-dispute-form-shaped URL token that isn't byte-exact back
# to the canonical DISPUTE_URL. Safe to run unconditionally on every reply
# (any intent): the lookalike pattern is specific enough it can only ever
# match a genuine attempt at this one URL.
_DISPUTE_URL_LOOKALIKE_RE = re.compile(r"https?://\S*hdfc\S*dispute-form\S*", re.IGNORECASE)


def repair_dispute_url_in_reply(text: str | None) -> str | None:
    if not text or DISPUTE_URL in text:
        return text
    return _DISPUTE_URL_LOOKALIKE_RE.sub(DISPUTE_URL, text)

INTENT_PROMPT_FILES = {
    "inquire": INTENTS_DIR / "transaction_prompt.txt",
    "decline": INTENTS_DIR / "decline_prompt.txt",
    "dispute": INTENTS_DIR / "dispute_prompt.txt",
}

# ---------------------------------------------------------------------------
# Cancel vocabulary
# ---------------------------------------------------------------------------

CANCEL_PHRASES: frozenset[str] = frozenset({
    "cancel",
    "never mind",
    "nevermind",
    "forget it",
    "forget",
    "start over",
    "restart",
    "reset",
    "clear",
    "clear chat",
    "clear conversation",
    "clear history",
    "reset chat",
    "reset conversation",
    "end conversation",
    "end chat",
    "exit",
    "quit",
})

# Item 7 — conversational closers. These are pure sign-off / gratitude
# utterances that used to fall through intent classification to the generic
# "I wasn't able to understand" fallback (or, for "bye", used to wipe the
# session with a jarring "Conversation cleared" reply). They are matched as
# whole normalized phrases only, so a mid-sentence "thanks for that, now show
# my amazon transactions" is NOT captured here. Bare ambiguous affirmations
# ("ok", "good", "yes") are deliberately excluded — they can be answers to a
# clarification question.
FAREWELL_CLOSERS: frozenset[str] = frozenset({
    "bye", "goodbye", "good bye", "bye bye", "byebye",
    "ok bye", "okay bye", "ok goodbye", "see you", "see ya",
})

THANKS_CLOSERS: frozenset[str] = frozenset({
    "thanks", "thank you", "thankyou", "thank u", "ty", "thx",
    "thanks a lot", "thanks so much", "thank you so much", "many thanks",
    "ok thanks", "okay thanks", "ok thank you", "thanks bye", "thanks and bye",
    "ok good", "ok great", "ok cool", "ok perfect", "ok nice", "ok got it",
    "great thanks", "cool thanks", "perfect thanks", "awesome thanks",
    "no thanks", "no thank you", "nothing else", "that's all", "thats all",
    "that is all", "that's it", "thats it", "cheers", "appreciate it",
})

CANCEL_CLEAR_DEFAULTS: dict = {
    "selected_transaction": None,
    "selection_method": None,
    "last_transaction_results": [],
    "candidate_transactions": [],
    "pending_intent": None,
    "awaiting_selection": False,
    "current_intent": None,
    "composed_system_prompt": "",
    "pipeline_result": None,
    "awaiting_dispute_confirmation": False,
    "dispute_context": None,
    "decline_detail_mode": False,
    "decline_type_lock": None,
    "decline_limit_lock": None,
    "last_query_text": None,
}


# ---------------------------------------------------------------------------
# Prompt helpers
# ---------------------------------------------------------------------------

def _load_prompt(path: Path) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    return ""


INTENT_FORMATTING_SECTION_TITLES: dict[str, set[str]] = {
    "inquire": {
        "PRESENTING TRANSACTIONS",
        "SUMMARY (show when count > 1)",
        "ZERO RESULTS",
        "FUTURE DATE RANGE",
        "LARGE RESULT SETS",
    },
    "decline": {
        "PRESENTING DECLINES — TWO MODES",
        "CUSTOMER-FRIENDLY REASON LANGUAGE",
        "RECOMMENDATIONS",
        "LARGE RESULT SETS",
        "ZERO RESULTS",
    },
    "dispute": {
        "STEP 1 — SHOW THE TRANSACTION BEING DISPUTED",
        "STEP 2 — PRESENT WHAT WE KNOW",
        "STEP 3 — RESPOND TO CUSTOMER'S ANSWER",
        "STEP 4 — AFTER PROVIDING THE DISPUTE LINK",
    },
}


def _split_prompt_sections(prompt_text: str) -> list[tuple[str | None, list[str]]]:
    """
    Split a prompt file into titled sections.

    A titled section is recognized as:
      <TITLE LINE>
      <underline of '=' or '-'>
    """
    lines = prompt_text.splitlines()
    sections: list[tuple[str | None, list[str]]] = []
    current_title: str | None = None
    current_lines: list[str] = []
    i = 0

    while i < len(lines):
        line = lines[i]
        next_line = lines[i + 1] if i + 1 < len(lines) else ""
        has_underline = bool(re.fullmatch(r"[=-]{3,}", next_line.strip()))
        if line.strip() and has_underline:
            if current_lines:
                sections.append((current_title, current_lines))
            current_title = line.strip()
            current_lines = [line, next_line]
            i += 2
            continue

        current_lines.append(line)
        i += 1

    if current_lines:
        sections.append((current_title, current_lines))

    return sections


def _intent_prompt_for_tool_selection(intent: str | None) -> str:
    """
    Load the intent prompt and remove response-formatting-heavy sections.
    """
    path = INTENT_PROMPT_FILES.get(intent or "")
    if not path:
        return ""

    full_text = _load_prompt(path)
    if not full_text:
        return ""

    drop_titles = INTENT_FORMATTING_SECTION_TITLES.get(intent or "", set())
    if not drop_titles:
        return full_text

    kept_sections: list[str] = []
    for title, section_lines in _split_prompt_sections(full_text):
        if title in drop_titles:
            continue
        kept_sections.append("\n".join(section_lines).strip("\n"))

    return "\n\n".join(s for s in kept_sections if s).strip()


def build_composed_prompt(intent: str | None = None) -> str:
    """Compose base + intent-specific text for the TOOL-SELECTION call.

    Response-formatting rules are deliberately NOT included here. The
    responses for inquiry, decline (list + detail), and dispute's opening
    turn are now rendered deterministically in Python (see formatters/), so
    the model that only selects a tool never needs table/summary/currency/
    formatting rules — that content lived in transaction_prompt.txt,
    decline_prompt.txt, and base_prompt's FORMATTING/TABLE sections and has
    been removed from this path (Part C token reduction).

    The dispute Step-3 reply turn is the one path that still needs a model
    call (genuine language understanding of the customer's answer), so for
    intent == "dispute_step3" we compose dispute_prompt.txt's rules on top of
    the base. All other (tool-selection) paths are intent-uniform and get the
    lean base only.
    """
    parts = get_prompt_parts(intent=intent)
    if parts["intent_specific"]:
        return parts["base"] + "\n\n" + parts["intent_specific"]
    return parts["base"]


def get_prompt_parts(intent: str | None = None) -> dict[str, str]:
    """Return stage-labeled prompt parts before CURRENT TURN DATA is appended."""
    base = _load_prompt(BASE_PROMPT_PATH)
    if intent == "dispute_step3":
        return {
            "base": base,
            "intent_specific": _load_prompt(INTENT_PROMPT_FILES["dispute"]),
        }
    return {
        "base": base,
        "intent_specific": _intent_prompt_for_tool_selection(intent),
    }


def build_resolved_context_block(pipeline_result: dict) -> str:
    """Build advisory CURRENT TURN DATA block (part 3 of composition)."""
    payload = {k: v for k, v in pipeline_result.items() if k != "status"}
    if payload.get("intent_tier") == "DIRECT":
        confidence_line = "intent_tier is DIRECT (high confidence)."
    else:
        confidence_line = (
            "intent_tier is not DIRECT; detected_intent may need extra caution."
        )
    return (
        "\n\n==========================================\n"
        "CURRENT TURN DATA (computed for this message)\n"
        "==========================================\n"
        f"{json.dumps(payload, indent=2)}\n\n"
        "This block contains deterministic pre-model context only. "
        + confidence_line
    )


def get_dynamic_instruction(tool_context: ToolContext) -> str:
    stored = tool_context.state.get("composed_system_prompt")
    base = stored if stored else _load_prompt(BASE_PROMPT_PATH)

    pipeline_result = tool_context.state.get("pipeline_result")
    if not pipeline_result or pipeline_result.get("status") != "ready":
        return base
    return base + build_resolved_context_block(pipeline_result)


# ---------------------------------------------------------------------------
# State management
# ---------------------------------------------------------------------------

def _clear_pending(tool_context: ToolContext) -> None:
    """
    Clear mid-flow clarify flags after any intent is fully resolved.

    MUST be called whenever a turn resolves to status="ready" for any intent
    that ISN'T itself re-arming a narrowing/confirmation window immediately
    after (those call transition() directly to the state they actually want).
    Without this, pending_intent + awaiting_selection persist in ADK session
    state across turns indefinitely, locking every subsequent query to the
    same intent regardless of what the customer actually asks.

    Deliberately does NOT touch last_transaction_results / selected_transaction
    — those are per-turn render payload (see nodes/conversation_state.py's own
    docstring), and a decline turn that calls this immediately re-arms its own
    AWAITING_DECLINE_SELECTION window right after, still needing this turn's
    resolved list/selection intact. Callers that are abandoning a flow on a
    genuine topic switch (not just resolving it) must clear those explicitly
    themselves — see the call site in the mid-flow intent-switch branch below.
    """
    transition(tool_context, ConversationState.IDLE)


_TOPIC_SIGNAL_WORDS: frozenset[str] = frozenset({
    "show", "list", "display", "tell", "give", "get",
    "transactions", "payments", "charges", "purchases",
    "declined", "declines", "failed", "dispute", "history",
    "spending", "spent", "expenses", "credits", "debits",
})

_CLARIFICATION_ONLY_RE = re.compile(
    r"^[\w\s,₹\.]+$"  # no question marks, no imperative verbs
)


def _is_clarification_reply(query: str) -> bool:
    """
    Return True when the query looks like a direct answer to our clarification
    question rather than a topic switch.

    Heuristic: short query (≤6 tokens) that contains no topic-signal words.
    Examples that return True:  "last 15 days", "31st may", "amazon pay",
                                "yes", "the first one", "6974"
    Examples that return False: "show my dining transactions",
                                "why was my card declined"
    """
    tokens = [t for t in re.split(r"\W+", query.lower()) if t]
    if len(tokens) > 6:
        return False
    return not any(t in _TOPIC_SIGNAL_WORDS for t in tokens)


def _detect_intent_switch(
    current_rag_intent: str,
    pending_intent: str | None,
    query: str = "",
) -> bool:
    """
    Return True when the customer has clearly moved to a new topic.

    Conditions (ALL must be true):
      - We are mid-flow (pending_intent is set)
      - RAG classifies a DIFFERENT, in-scope intent
      - The query is NOT a short clarification reply (date/amount/ordinal/yes)

    Item 3: we deliberately do NOT require DIRECT confidence here. A perfectly
    ordinary inquiry mid-flow — "show the transactions on 22nd may 2025" —
    classifies as inquire at CLARIFY/LLM tier (a specific unseeded date lowers
    RAG confidence), yet it is unmistakably a fresh command, not an answer to
    "which transaction would you like to dispute?". Gating release on DIRECT
    trapped exactly these messages inside the dispute-narrowing loop, which
    then mis-selected an unrelated transaction. The `not _is_clarification_reply`
    guard is what keeps genuine in-flow answers ("no", "amazon", "the second
    one", "last 15 days") in the current flow — those are short and carry no
    topic-signal words — so relaxing the tier does not leak them out.
    """
    return bool(
        pending_intent
        and current_rag_intent != pending_intent
        and current_rag_intent != "out_of_scope"
        and not _is_clarification_reply(query)
    )


def _dispute_db_fallback(query: str, filters, known_merchant: str | None = None) -> list[dict]:
    parsed_date = extract_date_signal(query)
    # Prefer a merchant extracted fresh from THIS turn's query; fall back to
    # whatever merchant was already established earlier in the dispute flow
    # (e.g. "swiggy" from an earlier turn, when this turn is just a bare date).
    resolved_merchant = (
        resolve_merchant(filters.merchant) if filters.merchant
        else (resolve_merchant(known_merchant) if known_merchant else None)
    )


    month_signal = extract_month_signal(query)
    # Bug 8 fix (part 2): a date/month signal that was PRESENT in the query
    # but matched nothing must not fall through to the unscoped "every
    # transaction for this merchant" catch-all below — that silently
    # discards what the customer just said and hands transaction_selector a
    # broad list where its amount-regex can spuriously match a year-shaped
    # number (e.g. "2020") against an unrelated record (a Bug-B-class silent
    # wrong pick). Only reached now known_merchant can populate resolved_merchant
    # from a STALE prior turn rather than only a fresh mention this turn.
    has_date_signal = month_signal is not None or parsed_date is not None

    if month_signal and resolved_merchant:
        year, month = month_signal
        month_start = date(year, month, 1)
        next_month = month_start.replace(day=28) + timedelta(days=4)
        month_end = next_month - timedelta(days=next_month.day)
        results = fetch_transactions_internal(
            merchant=resolved_merchant,
            start_date=month_start.isoformat(),
            end_date=month_end.isoformat(),
            limit=50,
        )
        if results:
            return results

    if parsed_date is not None and resolved_merchant:
        year = parsed_date.year if parsed_date.year != 1900 else date.today().year
        try:
            iso = date(year, parsed_date.month, parsed_date.day).isoformat()
        except ValueError:
            iso = None
        if iso:
            month_start = date(year, parsed_date.month, 1)
            next_month = month_start.replace(day=28) + timedelta(days=4)
            month_end = next_month - timedelta(days=next_month.day)
            results = fetch_transactions_internal(
                merchant=resolved_merchant,
                start_date=month_start.isoformat(),
                end_date=month_end.isoformat(),
                limit=50,
            )
            if results:
                return results

    if parsed_date is not None:
        year = parsed_date.year if parsed_date.year != 1900 else date.today().year
        try:
            iso = date(year, parsed_date.month, parsed_date.day).isoformat()
        except ValueError:
            iso = None
        if iso:
            return fetch_transactions_internal(start_date=iso, end_date=iso, limit=50)

    if resolved_merchant and not has_date_signal:
        return fetch_transactions_internal(merchant=resolved_merchant, limit=50)

    if filters.min_amount is not None or filters.max_amount is not None:
        return fetch_transactions_internal(
            min_amount=filters.min_amount, max_amount=filters.max_amount, limit=50,
        )

    return []


def _decline_db_fallback(query: str, filters) -> list[dict]:
    """Mirrors _dispute_db_fallback (Bug 4) for the decline flow.

    decline_summary_tool's own default window (30 days) and per-type display
    cap (DECLINE_DISPLAY_LIMIT=15) mean last_transaction_results after a
    broad/unscoped decline browse only ever holds the customer's MOST RECENT
    declines, not their full history. An ordinal ("the first one") should
    stay scoped to that displayed subset — it's a positional reference — but
    an explicit, unambiguous merchant name ("the ajio one", "netflix") is
    unambiguous regardless of whether that merchant happens to be recent
    enough to be on screen, so it must search the full decline history
    instead of failing just because the merchant wasn't in the last 15.
    """
    resolved_merchant = resolve_merchant(filters.merchant) if filters.merchant else None
    if not resolved_merchant:
        return []
    return fetch_declines_internal(merchant=resolved_merchant, limit=50)


# ---------------------------------------------------------------------------
# Decline narrowing (mirror of the dispute candidate flow)
# ---------------------------------------------------------------------------

# How many declines to enumerate in a narrowing prompt before we stop listing
# and just ask for a date/amount. A pick-list of 10 is scannable; 30+ isn't.
DECLINE_NARROW_DISPLAY = 10

# Words that mean "I actually want the whole list, don't narrow" — the escape
# hatch out of the narrowing prompt so a genuine list request still works.
_FULL_LIST_RE = re.compile(
    r"\b(all|everything|every one|every single|full list|list them|show them all|entire)\b",
    re.IGNORECASE,
)


def _wants_full_decline_list(query: str) -> bool:
    return bool(_FULL_LIST_RE.search(query))


# Recency for declines is detected from the QUERY TEXT, not filters.limit: the
# Gemini extractor sets limit inconsistently for these phrasings (e.g. "last
# authentication decline" comes back with limit=None). "last N" is a per-type
# count; a bare superlative means the single most recent. Date phrases ("last
# week", "last 7 days") are explicitly excluded so they stay dates, not counts.
_DECLINE_COUNT_RE = re.compile(
    r"\b(?:last|latest|top|recent)\s+(\d{1,3})\b(?!\s*(?:days?|weeks?|months?|years?))",
    re.IGNORECASE,
)
_DECLINE_RECENCY_RE = re.compile(
    r"\b(?:latest|newest)\b|\bmost\s+recent\b|"
    r"\blast\b(?!\s+(?:week|month|year|quarter|few|couple|\d))",
    re.IGNORECASE,
)


def _decline_recency_n(query: str, filters) -> int | None:
    """Return the per-type recency count N for a decline query, or None.

    N>1  -> "last N" list; N==1 -> single most-recent. None -> no recency signal.
    """
    m = _DECLINE_COUNT_RE.search(query)
    if m:
        return int(m.group(1))
    if _DECLINE_RECENCY_RE.search(query):
        return 1
    # Fall back to an extractor-provided limit (e.g. "show me 10 declines").
    if getattr(filters, "limit", None) is not None:
        return filters.limit
    return None


def _decline_sort_key(txn: dict):
    return str(txn.get("decline_date") or txn.get("transaction_date") or "")


def _decline_row(i: int, txn: dict) -> str:
    dt = txn.get("decline_date") or txn.get("transaction_date") or ""
    desc = txn.get("merchant") or txn.get("transaction_description") or "Unknown"
    amt = txn.get("amount", "")
    return f"  {i}. {dt} · {desc} · ₹{amt}"


def _decline_narrow_prompt(matches: list[dict], merchant: str | None) -> str:
    """Numbered pick-list + guidance, mirroring the dispute candidate prompt.

    When the candidate set spans BOTH decline types (no type was specified),
    the list is split into clearly-labeled Authentication / Authorization groups
    — never one undifferentiated list — while keeping a single continuous
    numbering so transaction_selector's ordinal resolution ("the 5th one") maps
    straight into `matches`. `matches` MUST be ordered auth-first then authz to
    match this numbering.
    """
    shown = matches[:DECLINE_NARROW_DISPLAY]
    types_present = [t for t in ("authentication", "authorization")
                     if any(m.get("decline_type") == t for m in shown)]

    if len(types_present) > 1:
        blocks: list[str] = []
        idx = 1
        for t in types_present:
            label = "Authentication" if t == "authentication" else "Authorization"
            group = [m for m in shown if m.get("decline_type") == t]
            rows = [f"{label} declines:"]
            for txn in group:
                rows.append(_decline_row(idx, txn))
                idx += 1
            blocks.append("\n".join(rows))
        options = "\n\n".join(blocks)
    else:
        options = "\n".join(_decline_row(i, txn) for i, txn in enumerate(shown, start=1))

    who = f" {merchant}" if merchant else ""
    header = f"I found {len(matches)} declined{who} payments."
    more = ""
    if len(matches) > DECLINE_NARROW_DISPLAY:
        more = (
            f"\n…and {len(matches) - DECLINE_NARROW_DISPLAY} more "
            f"(showing the {DECLINE_NARROW_DISPLAY} most recent)."
        )
    return (
        f"{header} Which one would you like me to explain?\n{options}{more}\n"
        "You can say the number, the date, or the amount — "
        "or say 'show all' to list them all."
    )


def _pin_filters_to_decline(filters, txn: dict) -> None:
    """Scope the filters to exactly one declined transaction so detail mode
    renders that single decline's reason, not every decline that shares its
    merchant. Date + merchant on one day resolves to one record."""
    dt = txn.get("decline_date") or txn.get("transaction_date")
    if dt:
        filters.start_date = str(dt)
        filters.end_date = str(dt)
    merchant = resolve_merchant(
        txn.get("merchant") or txn.get("transaction_description") or ""
    )
    if merchant:
        filters.merchant = merchant


# ---------------------------------------------------------------------------
# Dispute Step-3 (reply to "does this look right / do you not recognise it?")
# ---------------------------------------------------------------------------

def _handle_dispute_confirmation(query: str, tool_context: ToolContext) -> dict | None:
    """Route the customer's answer to the dispute opening question.

    Returns a ready result (routed to the model with the dispute Step-3 rules
    and stored dispute_context) when the turn is a genuine answer. Returns None
    — after clearing the confirmation flag — when the customer has clearly
    changed the subject, so the caller falls through to the normal pipeline.

    Step-3 stays a MODEL turn on purpose: interpreting confirm / wrong-merchant
    / recognises-it-after-all needs real language understanding, not a rigid
    template. The model gets dispute_context (merchant + dispute_url) as
    advisory data and branches per prompts/dispute_prompt.txt Step 3.
    """
    # Topic-switch guard: a non-dispute intent that isn't a short
    # clarification-style reply counts as abandoning the dispute. Mirrors
    # _detect_intent_switch (Item 3): we do NOT require DIRECT confidence, so an
    # ordinary inquiry that happens to land at CLARIFY/LLM tier ("show the
    # transactions on 22nd may 2025") still releases the confirmation window,
    # while "no" / "yes" / "wrong merchant" stay in the Step-3 flow because
    # they are clarification-shaped.
    rag = intent_node(query)
    if (
        rag["intent"] not in ("dispute", "out_of_scope")
        and not _is_clarification_reply(query)
    ):
        # Genuine topic switch at the confirmation turn: clear the resolved
        # transaction along with the flow-control state, same as the
        # mid-narrowing switch above -- otherwise the customer's NEXT,
        # unrelated query can still see this dispute's selected_transaction/
        # last_transaction_results sitting in state.
        transition(tool_context, ConversationState.IDLE)
        tool_context.state["last_transaction_results"] = []
        tool_context.state["selected_transaction"] = None
        tool_context.state["selection_method"] = None
        return None

    dispute_context = tool_context.state.get("dispute_context") or {}

    # A mid-flow selection (e.g. "the 5th one" after an earlier ambiguous
    # match) may have resolved selected_transaction to something DIFFERENT
    # from what dispute_context was built with at dispute-open. Always
    # prefer the freshest resolved transaction over the stale snapshot.
    fresh_selection = tool_context.state.get("selected_transaction")
    if fresh_selection:
        dispute_context = dict(dispute_context)
        dispute_context["selected_transaction"] = fresh_selection
        dispute_context["merchant"] = (
            fresh_selection.get("transaction_description")
            or fresh_selection.get("merchant")
            or dispute_context.get("merchant")
        )

    # One confirmation turn — clear the flag so we don't trap every later turn.
    # The Step-3 answer fully resolves the dispute exchange, so this is a
    # transition to IDLE, not a re-arm of any narrowing/confirmation window.
    transition(tool_context, ConversationState.IDLE)
    # Signals the dispute formatter to NOT template this turn even if the model
    # re-calls get_auth_trans_details: Step 3 is model-formatted, not Steps 1-2.
    tool_context.state["dispute_step3_active"] = True

    parts = get_prompt_parts("dispute_step3")
    composed = build_composed_prompt("dispute_step3")
    tool_context.state["composed_system_prompt"] = composed
    tool_context.state["composed_prompt_parts"] = parts
    tool_context.state["current_intent"] = "dispute"

    ready_result = {
        "status": "ready",
        "detected_intent": "dispute",
        "dispute_step": 3,
        "customer_reply": query,
        "dispute_context": {
            "merchant": dispute_context.get("merchant"),
            "dispute_url": dispute_context.get("dispute_url", DISPUTE_URL),
            "selected_transaction": dispute_context.get("selected_transaction"),
        },
        "routing_guidance": (
            "The customer is answering the yes/no question 'Do you recognise "
            "this transaction?'. Do NOT call any tool. Respond per DISPUTE "
            "ASSISTANCE Step 3 using dispute_context: a 'yes' (they recognise "
            "it) -> acknowledge, thank them, do NOT give the link; a 'no' (they "
            "do not recognise it) -> provide the dispute_url; if they say the "
            "merchant/transaction shown is the WRONG one, ask them to identify "
            "the correct one; if they change their mind and now recognise it, "
            "acknowledge and close."
        ),
    }
    tool_context.state["pipeline_result"] = ready_result
    return ready_result


# ---------------------------------------------------------------------------
# Main pre-pipeline
# ---------------------------------------------------------------------------

def run_pre_pipeline(
    query: str,
    tool_context: ToolContext,
) -> dict:
    # Raw current-turn query text, readable off state -- nothing before this
    # session stored it (only the dispute Step-3 "customer_reply" key did,
    # scoped to that one turn type). Needed by agents/qwen_prompt.py's
    # CUSTOMER MESSAGE block, which pins the resolved/missing data to the
    # exact text it was resolved from. Additive only -- no other backend
    # reads this key.
    tool_context.state["last_query_text"] = query

    # ── 1. Cancel detection ───────────────────────────────────────────────────
    if query.lower().strip() in CANCEL_PHRASES:
        for key, val in CANCEL_CLEAR_DEFAULTS.items():
            tool_context.state[key] = val
        transition(tool_context, ConversationState.IDLE)
        return {
            "status": "cancelled",
            "message": "Conversation cleared. How can I help you?",
            # Signals run_pre_pipeline_turn to also recreate the ADK session
            # (wiping event/message history), not just this dict of pipeline
            # bookkeeping keys. Without this, "clear" resets our own state
            # but the model still sees the entire prior transcript on every
            # later turn -- CANCEL_CLEAR_DEFAULTS was never a full reset by
            # itself.
            "reset_session": True,
        }

    # ── 1a. Conversational closers (Item 7) ───────────────────────────────────
    # A lightweight whole-phrase check BEFORE intent classification, so common
    # sign-offs get a graceful acknowledgment instead of the generic fallback.
    _closer = query.lower().strip().rstrip("!. ")
    if _closer in FAREWELL_CLOSERS:
        for key, val in CANCEL_CLEAR_DEFAULTS.items():
            tool_context.state[key] = val
        transition(tool_context, ConversationState.IDLE)
        return {
            "status": "closed",
            "message": (
                "Thank you for using the HDFC Bank Credit Card Assistant. "
                "Have a great day!"
            ),
            # Same full reset as CANCEL_PHRASES -- a farewell also wipes
            # CANCEL_CLEAR_DEFAULTS, so it gets the same session-history
            # reset. THANKS_CLOSERS below deliberately does neither: that
            # path expects the conversation to continue.
            "reset_session": True,
        }
    if _closer in THANKS_CLOSERS:
        return {
            "status": "closed",
            "message": (
                "You're welcome! Is there anything else I can help you with — "
                "your transactions, declined payments, or a dispute?"
            ),
        }

    pending_intent: str | None = tool_context.state.get("pending_intent")
    awaiting_selection: bool = tool_context.state.get("awaiting_selection", False)

    # Transient, single-turn flag consumed by the dispute formatter. Reset
    # every turn; _handle_dispute_confirmation re-sets it when this turn is a
    # Step-3 answer.
    tool_context.state["dispute_step3_active"] = False

    # Optional evidence trace (item 12). Assembled from data the pipeline
    # already computes; serialized to the client only when TRACE_RESPONSE is
    # set (see api.py). It is NOT model chain-of-thought.
    trace_on = bool(os.getenv("TRACE_RESPONSE"))
    param_trace: dict = {}

    try:
        # ── 1b. Dispute Step-3 window ─────────────────────────────────────────
        # After the dispute opening turn asked "does this look right, or do you
        # not recognise this charge?", THIS turn is the customer's answer.
        # Route it to the model with the dispute Step-3 rules + stored dispute
        # context, unless the customer has clearly changed the subject.
        if tool_context.state.get("awaiting_dispute_confirmation"):
            step3 = _handle_dispute_confirmation(query, tool_context)
            if step3 is not None:
                return step3
            # else: customer switched topic — flag already cleared, fall
            # through into the normal pipeline below.

        # ── 2. Intent detection ───────────────────────────────────────────────
        t0 = time.perf_counter() #START LOG -------------------------------------------------------------------------
        if pending_intent and awaiting_selection:
            # Mid-flow: we're waiting for the customer to specify a transaction.
            # Always check RAG — if RAG is highly confident about a DIFFERENT
            # intent (e.g. "show my dining transactions" after a stuck decline
            # clarify), honour the switch and release the lock.
            rag_result = intent_node(query)

            if _detect_intent_switch(
                rag_result["intent"],
                pending_intent,
                query=query,
            ):
                # Customer clearly abandoned the prior flow. Clear the
                # flow-control fields (_clear_pending) AND the abandoned
                # flow's render payload (last_transaction_results,
                # selected_transaction, selection_method) -- transition()
                # deliberately leaves those alone since they're not
                # flow-control state, but that meant a genuine topic switch
                # used to leave the OLD flow's candidate list sitting in
                # state for the new, unrelated intent. Observed live: "I
                # don't recognize the swiggy charge" (dispute, 50 candidates
                # loaded) -> "show my declines" correctly flipped intent to
                # decline, but §6's stale "selected_transaction is None"
                # re-show-candidates block then rendered the 50 leftover
                # Swiggy dispute rows as if they were a failed decline
                # narrowing, instead of a fresh decline browse. Safe to clear
                # here specifically (unlike inside _clear_pending itself,
                # which also fires on routine same-flow continuations that
                # still need this turn's list/selection intact): this branch
                # only runs when the flow is being genuinely abandoned.
                _clear_pending(tool_context)
                tool_context.state["last_transaction_results"] = []
                tool_context.state["selected_transaction"] = None
                tool_context.state["selection_method"] = None
                prediction = rag_result
            else:
                # Stay in the current flow.
                prediction = {
                    "intent": pending_intent,
                    "decision": "EXECUTE",
                    "confidence": 1.0,
                }
        else:
            prediction = intent_node(query)
            log.info("[timing] intent: %.3fs", time.perf_counter() - t0)# END LOG -------------------------------------------------------------------------

            # Passive production-traffic mining (write-only, LLM/CLARIFY tier
            # only): stashed into state here, before the clarify short-circuit
            # below, so it reaches api.py/main.py's state_delta on every path
            # -- clarify included, which never otherwise returns a tool
            # context state change.
            tool_context.state["last_intent_tier"] = prediction.get("decision")
            tool_context.state["last_detected_intent"] = prediction.get("intent")

            # ── 3. Clarify check ──────────────────────────────────────────────
            if prediction["decision"] == "CLARIFY":
                return {
                    "status": "clarify",
                    "message": (
                        "I wasn't able to understand your request clearly. "
                        "Could you rephrase it? For example: "
                        "'Show my last 10 transactions', "
                        "'Why was my Swiggy payment declined?', or "
                        "'I want to dispute a charge from Amazon'."
                    ),
                }

        intent: str = prediction["intent"]
        intent_ms = round((time.perf_counter() - t0) * 1000, 1)

        # ── 4. Parameter extraction ───────────────────────────────────────────
        t1 = time.perf_counter() # START LOG -------------------------------------------------------------------------
        filters = parameter_node(
            query=query, intent=intent, trace=param_trace if trace_on else None
        )
        params_ms = round((time.perf_counter() - t1) * 1000, 1)
        log.info("[timing] params: %.3fs", time.perf_counter() - t1) # END LOG -------------------------------------------------------------------------
        # ── 5. Conversation resolver ──────────────────────────────────────────
        filters = conversation_resolver(
            query=query,
            filters=filters,
            tool_context=tool_context,
            intent=intent,
        )

        # Fresh dispute turn: don't resolve against leftover results from a
        # DECLINE list specifically — dispute must resolve against successful
        # transactions only, and a decline list is the wrong data source.
        # An inquire-sourced list (or no pending_intent at all) is left alone:
        # inquire results ARE successful transactions, exactly what dispute
        # needs, so a customer referencing a list they were just shown by an
        # inquire question should still resolve correctly.
        if intent == "dispute" and pending_intent == "decline":
            tool_context.state["last_transaction_results"] = []

        # ── 6. Transaction selector ───────────────────────────────────────────
        transaction_selector(query=query, tool_context=tool_context)

        # Re-read AFTER selector — it may have written selected_transaction.
        selected_transaction = tool_context.state.get("selected_transaction")

        # ── 6b. Dispute DB fallback (Bug 4) ────────────────────────────────────
        # Mid-dispute-narrowing, but the customer's signal (date/merchant/
        # amount) doesn't match anything in the currently-loaded
        # last_transaction_results (e.g. that list was actually a decline
        # list, or simply doesn't contain the date mentioned). Instead of
        # re-asking the same clarify question, query the DB directly for
        # that signal.
        db_fallback_found_new_candidates = False
        if (
            intent == "dispute"
            and awaiting_selection
            and selected_transaction is None
            and not tool_context.state.get("candidate_transactions")
        ):
            _dispute_ctx = tool_context.state.get("dispute_context") or {}
            fallback_results = _dispute_db_fallback(
                query, filters, known_merchant=_dispute_ctx.get("merchant")
            )
            if fallback_results:
                tool_context.state["last_transaction_results"] = fallback_results
                transaction_selector(query=query, tool_context=tool_context)
                selected_transaction = tool_context.state.get("selected_transaction")
                # Bug 8 fix (part 3): the DB fallback DID find real matches for
                # the customer's signal (e.g. 20 real December-2025 Swiggy
                # transactions) even though transaction_selector couldn't narrow
                # them to exactly one. Saying "I couldn't find a match" here
                # would be false — it found 20 matches, just too many to pick
                # one automatically. Use accurate wording for this case,
                # distinct from the genuine zero-match case below.
                if selected_transaction is None:
                    db_fallback_found_new_candidates = True

        # ── 6c. Decline DB fallback (mirrors 6b for decline) ───────────────────
        # Same rationale as the dispute fallback above, applied to decline
        # narrowing: an explicit merchant name that isn't in the currently
        # displayed (recency/display-limited) list should still search the
        # customer's full decline history rather than fail. Ordinals stay
        # scoped to the displayed list — they resolve in transaction_selector
        # at step 6, before this fallback is ever reached.
        if (
            intent == "decline"
            and awaiting_selection
            and selected_transaction is None
            and not tool_context.state.get("candidate_transactions")
        ):
            fallback_results = _decline_db_fallback(query, filters)
            if fallback_results:
                tool_context.state["last_transaction_results"] = fallback_results
                transaction_selector(query=query, tool_context=tool_context)
                selected_transaction = tool_context.state.get("selected_transaction")
                if selected_transaction is None:
                    db_fallback_found_new_candidates = True

    # Bug B fix: if the DB fallback ALSO found nothing, don't fall through
        # to a model turn (which may guess at a candidate) — re-show whatever
        # was already narrowed and say plainly that the given signal didn't
        # match, so the customer can try again with a clearer signal.
        if selected_transaction is None:
                    prior_candidates = tool_context.state.get("last_transaction_results", [])
                    if prior_candidates:
                        # Bug (overnight hardening pass, Task 3): when the DB
                        # fallback's own merchant-only search comes back large
                        # (up to its own limit=50, e.g. "the amount was around
                        # 1500" narrowing nothing and falling back to every
                        # Amazon transaction), dumping all of them into one
                        # numbered list is unusable — same display-cap
                        # convention as _decline_narrow_prompt's
                        # DECLINE_NARROW_DISPLAY, applied here. Ordinals still
                        # resolve against the FULL prior_candidates list in
                        # transaction_selector regardless of what's shown, so
                        # "the first one" stays correct even when truncated.
                        display_cap = DECLINE_NARROW_DISPLAY
                        shown = prior_candidates[:display_cap]
                        lines = []
                        for i, txn in enumerate(shown, start=1):
                            desc = (
                                txn.get("transaction_description")
                                or txn.get("merchant")
                                or "Unknown"
                            )
                            amt = txn.get("amount", "")
                            dt = txn.get("transaction_date", "")
                            lines.append(f"  {i}. {dt} · {desc} · ₹{amt}")
                        options = "\n".join(lines)
                        too_many = len(prior_candidates) > display_cap
                        if too_many:
                            options += (
                                f"\n…and {len(prior_candidates) - display_cap} more "
                                f"(showing the {display_cap} most recent)."
                            )
                        # This block isn't gated on intent — it fires any time
                        # transaction_selector left selected_transaction unresolved
                        # against a non-empty prior list, which is also exactly
                        # what happens on a decline-flow date tie now that decline
                        # shares these same generic narrowing fields (candidates,
                        # awaiting_selection). It used to hardcode "dispute"
                        # wording/pending_intent unconditionally, which — before
                        # this branch existed — mislabeled a decline date-tie as a
                        # dispute one. Every intent other than decline keeps the
                        # prior (dispute-worded) behavior unchanged.
                        verb = "explain" if intent == "decline" else "dispute"
                        # This block re-shows last_transaction_results, not
                        # candidate_transactions, as the pick-list — but
                        # transaction_selector may have ALSO left a stale tied
                        # subset sitting in candidate_transactions this same
                        # turn (its own date-tie path sets that without ever
                        # setting selected_transaction). transition() clears
                        # candidate_transactions as part of every state it
                        # writes, so next turn's successful ordinal/amount
                        # pick doesn't trip step 7's candidate check on that
                        # leftover list and re-ask the same question again.
                        transition(
                            tool_context,
                            ConversationState.AWAITING_DECLINE_SELECTION
                            if intent == "decline"
                            else ConversationState.AWAITING_DISPUTE_SELECTION,
                            dispute_context=tool_context.state.get("dispute_context"),
                        )
                        if intent == "decline":
                            # Mirrors step 7's reset below: this is an early return
                            # past §9b/§9c, which would otherwise be the only place
                            # decline_detail_mode/type_lock/limit_lock get rewritten
                            # this turn — without this, a stale True from an earlier
                            # single-decline detail turn leaks into this ambiguous one.
                            tool_context.state["decline_detail_mode"] = False
                            tool_context.state["decline_type_lock"] = filters.decline_type
                            tool_context.state["decline_limit_lock"] = None
                        if db_fallback_found_new_candidates:
                            header = f"I found {len(prior_candidates)} matching transactions:\n{options}\n"
                        else:
                            header = f"I couldn't find a match for that among these:\n{options}\n"
                        closing = (
                            f"That's a lot to pick from — a specific date or the exact "
                            f"amount will narrow it down fastest. You can also say "
                            f"'the first one' or 'the second one'."
                            if too_many else
                            f"Which one would you like to {verb}? "
                            "You can say 'the first one', 'the second one', or mention the amount."
                        )
                        return {
                            "status": "clarify",
                            "message": header + closing,
                        }


        if (
            intent == "dispute"
            and selected_transaction is not None
            and tool_context.state.get("selection_method") == "merchant"
        ):
            all_txns = tool_context.state.get("last_transaction_results", [])
            same_merchant = [
                t for t in all_txns
                if (t.get("transaction_description") or t.get("merchant")) ==
                (selected_transaction.get("transaction_description") or selected_transaction.get("merchant"))
            ]
            if len(same_merchant) > 1:
                tool_context.state["candidate_transactions"] = same_merchant
                tool_context.state["selected_transaction"] = None
                # Bug 8 fix: this ambiguity path returns status="clarify" and
                # never reaches the "ready" branch below — the only other site
                # that writes dispute_context — so without this, a later turn's
                # _dispute_db_fallback(known_merchant=...) has nothing to search
                # with even though the merchant IS already established (all
                # same_merchant records share it by construction).
                resolved = resolve_merchant(
                    same_merchant[0].get("transaction_description")
                    or same_merchant[0].get("merchant")
                )
                existing_ctx = tool_context.state.get("dispute_context") or {}
                tool_context.state["dispute_context"] = {
                    "merchant": resolved,
                    "dispute_url": existing_ctx.get("dispute_url", DISPUTE_URL),
                    "selected_transaction": None,
                }

        # ── 7. Candidate check (date-tied disambiguation) ─────────────────────
        # Shared by dispute AND decline: transaction_selector's own step 5 sets
        # candidate_transactions whenever a date in the query matches multiple
        # records in last_transaction_results with no merchant signal to break
        # the tie (e.g. two declines on the same day, no merchant mentioned).
        # This handler is intent-generic — same numbered pick-list, same
        # "keep as last_transaction_results, arm awaiting_selection" pattern —
        # only the closing verb differs (previously dispute-only, which meant a
        # decline-flow date tie was silently dropped rather than surfaced).
        candidates: list[dict] = tool_context.state.get("candidate_transactions", [])
        if candidates and intent in ("dispute", "decline"):
            # Build a numbered list for the customer to pick from.
            lines = []
            for i, txn in enumerate(candidates, start=1):
                desc = (
                    txn.get("transaction_description")
                    or txn.get("merchant")
                    or "Unknown"
                )
                amt  = txn.get("amount", "")
                dt   = txn.get("transaction_date", "")
                lines.append(f"  {i}. {dt} · {desc} · ₹{amt}")
            options = "\n".join(lines)

            # Preserve candidates as the new transaction list so ordinal
            # references ("the first one") in the next turn resolve correctly.
            tool_context.state["last_transaction_results"] = candidates
            # dispute_context is deliberately preserved as an override here
            # (not left at the AWAITING_DISPUTE_SELECTION default of None):
            # the same_merchant block just above may have already set it this
            # same turn (Bug 8 fix) so a later turn's dispute DB fallback has
            # a merchant to search with; transition() would otherwise wipe it.
            transition(
                tool_context,
                ConversationState.AWAITING_DECLINE_SELECTION
                if intent == "decline"
                else ConversationState.AWAITING_DISPUTE_SELECTION,
                dispute_context=tool_context.state.get("dispute_context"),
            )
            if intent == "decline":
                # This is an early return past the point (§9b/§9c) that would
                # otherwise (re)compute these every decline turn — reset them
                # here the same way §9c's own narrow-clarify branch does, so a
                # stale decline_detail_mode=True from an earlier single-decline
                # detail turn never leaks into this ambiguous one.
                tool_context.state["decline_detail_mode"] = False
                tool_context.state["decline_type_lock"] = filters.decline_type
                tool_context.state["decline_limit_lock"] = None
                verb = "explain"
            else:
                verb = "dispute"
            return {
                "status": "clarify",
                "message": (
                    f"There are multiple transactions on that date:\n{options}\n"
                    f"Which one would you like to {verb}? "
                    "You can say 'the first one', 'the second one', or mention the amount."
                ),
            }

        # ── 7b. Dispute cold-start-with-filter candidate lookup (Case 2b) ──────
        # A dispute turn that names a merchant/date/amount in its VERY FIRST
        # turn (e.g. "I don't recognise the swiggy charge") never goes through
        # transaction_selector (last_transaction_results is empty — nothing
        # has been shown yet) or the mid-flow §6b DB fallback (gated on
        # awaiting_selection, which is False on a cold-start turn). Previously
        # this meant filters.merchant reached the "ready" branch unnarrowed —
        # get_auth_trans_details would confirm the MERCHANT (city/category)
        # without ever pinning down WHICH of that merchant's transactions is
        # being disputed. Mirrors §9c's decline "has_lookup" narrowing: search
        # the DB for this turn's signal, auto-select on exactly one match, and
        # narrow (via the same Date|Merchant|Type|Amount table inquire results
        # use, not a hand-rolled numbered list) when several match.
        if (
            intent == "dispute"
            and filters.merchant is not None
            and selected_transaction is None
            and not awaiting_selection
            and not tool_context.state.get("last_transaction_results")
        ):
            cold_start_matches = _dispute_db_fallback(query, filters)
            if len(cold_start_matches) == 1:
                tool_context.state["last_transaction_results"] = cold_start_matches
                tool_context.state["selected_transaction"] = cold_start_matches[0]
                selected_transaction = cold_start_matches[0]
            elif len(cold_start_matches) > 1:
                tool_context.state["last_transaction_results"] = cold_start_matches
                resolved = resolve_merchant(filters.merchant)
                transition(
                    tool_context,
                    ConversationState.AWAITING_DISPUTE_SELECTION,
                    dispute_context={
                        "merchant": resolved,
                        "dispute_url": DISPUTE_URL,
                        "selected_transaction": None,
                    },
                )
                shown = cold_start_matches[:DECLINE_NARROW_DISPLAY]
                table = render_transactions_table(shown)
                more = ""
                if len(cold_start_matches) > DECLINE_NARROW_DISPLAY:
                    more = (
                        f"\n…and {len(cold_start_matches) - DECLINE_NARROW_DISPLAY} more "
                        f"(showing the {DECLINE_NARROW_DISPLAY} most recent)."
                    )
                return {
                    "status": "clarify",
                    "message": (
                        f"I found {len(cold_start_matches)} {resolved or filters.merchant} "
                        f"charges. Which one do you not recognise?\n{table}{more}\n"
                        "You can say the date, the amount, or 'the first one'."
                    ),
                }
            # 0 matches: fall through unchanged — filters.merchant stays set,
            # the dispute guard below still lets the model confirm the named
            # merchant even without a specific transaction on file for it.

        # ── 8. Dispute guard ──────────────────────────────────────────────────
        # Priority A: transaction_selector resolved a specific record.
        # This handles BOTH single-turn ("I don't recognise the 3rd Amazon
        # charge") and multi-turn clarify cycles equally, without gating on
        # awaiting_selection (which is the original bug causing loops).
        if intent == "dispute" and selected_transaction:
            # Bug 3: clean "AJIO MUMBAI" / "AMAZON PAY BANGALORE" style raw
            # descriptions down to the canonical merchant name before it is
            # ever used as a LIKE filter against merchant_details, otherwise
            # get_auth_trans_details silently fails to find a match that
            # actually exists.
            #
            # Precedence fix: a resolved transaction is the ground truth of
            # what is being disputed, so its merchant OVERRIDES whatever the
            # current turn extracted — not just fills in when merchant is
            # None. Otherwise a coarse utterance ("the amazon one") whose
            # extraction yielded "Amazon India" would silently mislabel a
            # charge that transaction_selector actually resolved to
            # "Amazon Pay". Only overrides when the record yields a non-empty
            # merchant; single-turn "dispute my amazon charge" (no selected
            # transaction) still keeps its extracted merchant.
            raw_desc = (
                selected_transaction.get("transaction_description")
                or selected_transaction.get("merchant")
            )
            resolved = resolve_merchant(raw_desc)
            if resolved:
                filters.merchant = resolved

        if intent == "dispute" and filters.merchant is None:
            # Priority B: if the entire visible list is from one merchant,
            # auto-fill without asking. Most common case: "show my amazon
            # transactions" → "I don't recognise this transaction".
            last_results: list[dict] = tool_context.state.get(
                "last_transaction_results", []
            )
            if last_results:
                # Dedup on the RESOLVED canonical merchant, not the raw
                # description. Raw descriptions carry a city suffix
                # ("AMAZON INDIA BANGALORE" vs "AMAZON INDIA MUMBAI"), so the
                # old raw-string dedup saw a single-merchant Amazon list as
                # multiple distinct merchants and needlessly re-asked. Both
                # of those resolve to "Amazon India".
                unique = {
                    resolve_merchant(
                        r.get("transaction_description")
                        or r.get("merchant")
                        or ""
                    )
                    for r in last_results
                }
                unique.discard(None)
                unique.discard("")
                if len(unique) == 1:
                    best = last_results[0]
                    raw_desc = (
                        best.get("transaction_description")
                        or best.get("merchant")
                    )
                    filters.merchant = resolve_merchant(raw_desc)
                    tool_context.state["selected_transaction"] = best
                    selected_transaction = best

        if intent == "dispute" and filters.merchant is None:
            # No merchant signal at all.
            last_results: list[dict] = tool_context.state.get(
                "last_transaction_results", []
            )
            if not last_results:
                # Bug 5: cold start — pull up recent activity so the
                # customer has something to reference, the way a bank
                # teller would, instead of asking them to recall details
                # cold.
                recent = fetch_transactions_internal(
                    start_date=(date.today() - timedelta(days=30)).isoformat(),
                    end_date=date.today().isoformat(),
                    limit=15,
                )
                if recent:
                    tool_context.state["last_transaction_results"] = recent
                    lines = []
                    for i, txn in enumerate(recent, start=1):
                        desc = (
                            txn.get("transaction_description")
                            or txn.get("merchant")
                            or "Unknown"
                        )
                        amt = txn.get("amount", "")
                        dt = txn.get("transaction_date", "")
                        lines.append(f"  {i}. {dt} · {desc} · ₹{amt}")
                    options = "\n".join(lines)
                    transition(tool_context, ConversationState.AWAITING_DISPUTE_SELECTION)
                    return {
                        "status": "clarify",
                        "message": (
                            f"Here are your recent transactions:\n{options}\n"
                            "Which of these do you not recognise? You can say "
                            "the number, merchant name, date, or amount."
                        ),
                    }

            # Ask the customer.
            transition(tool_context, ConversationState.AWAITING_DISPUTE_SELECTION)
            return {
                "status": "clarify",
                "message": (
                    "Which transaction would you like to dispute? "
                    "You can mention the merchant name, amount, or approximate date."
                ),
            }

        # ── 9. Decline default (Bug 6) ──────────────────────────────────────────
        # Previously this blocked with a clarify question whenever no filter
        # was given at all. A real bank teller pulls up recent activity
        # first rather than asking "which one?" with nothing to go on.
        # decline_summary_tool also has its own 30-day default as a safety
        # net, but set it explicitly here too so is_specific_query below
        # sees a real value.
        if (
            intent == "decline"
            and filters.start_date is None
            and filters.end_date is None
            and filters.merchant is None
            and filters.min_amount is None
            and filters.max_amount is None
        ):
            latest = get_latest_decline_date()
            filters.start_date = (latest - timedelta(days=30)).isoformat()
            filters.end_date = latest.isoformat()

        # ── 9b. Decline detail mode (Bug 7 + Item 1) ────────────────────────────
        # Full reason/recommendation may ONLY render once the customer has
        # narrowed to exactly one declined transaction. "selected_transaction
        # is not None" is NOT sufficient: transaction_selector's merchant match
        # picks a single best record even when MANY declines share that
        # merchant, which used to flip detail mode on for every one of them
        # (e.g. "why was my swiggy payment declined?" -> full detail for 26
        # Swiggy declines). Gate on HOW the selection was made:
        #   single / ordinal / amount / date  -> genuinely one record -> detail
        #   merchant                           -> detail ONLY if that merchant
        #                                         matches exactly one record in
        #                                         the loaded list; otherwise the
        #                                         customer hasn't narrowed yet.
        decline_detail_mode = False
        # Decline redesign: the pipeline also LOCKS decline_type and the per-type
        # limit (mirroring decline_detail_mode) so "only that type is shown" and
        # "N per type for a recency list" are deterministic, not the model's to
        # decide. None = no lock. Always written to state below (even for
        # non-decline turns) so a stale lock never leaks forward.
        decline_type_lock: str | None = None
        decline_limit_lock: int | None = None
        if intent == "decline" and selected_transaction is not None:
            method = tool_context.state.get("selection_method")
            if method in ("single", "ordinal", "amount", "date"):
                decline_detail_mode = True
            elif method == "merchant" and filters.merchant is None:
                # filters.merchant is None here means this turn's merchant
                # signal came from context, not an explicit lookup this turn
                # (transaction_selector still resolved one via the loaded
                # list) — §9c's has_lookup branch below only activates on an
                # explicit filters.merchant, so this is the one case it can't
                # cover; keep the old same-merchant-uniqueness heuristic for
                # it. When filters.merchant IS set (an explicit "swiggy"-style
                # lookup this turn), deliberately do NOT decide detail_mode
                # here — §9c's has_lookup path below re-queries the DB for
                # every record actually matching that merchant (not just
                # what's in the possibly stale/display-capped
                # last_transaction_results) and is authoritative for it.
                # Bug fixed here: this branch used to run unconditionally,
                # comparing resolve_merchant(selected) by EXACT string against
                # last_results — but "Swiggy" and "Swiggy Instamart" resolve
                # to two different canonical merchants that both legitimately
                # substring-match a bare "swiggy" query. transaction_selector
                # picks ONE of them as its single "best" guess, and that
                # merchant happened to appear only once in the stale list, so
                # this heuristic wrongly declared detail_mode=True and
                # skipped §9c's narrowing entirely — observed live: "swiggy"
                # after "show my recent declines" jumped straight to one
                # Swiggy Instamart decline's full detail, silently hiding the
                # other real Swiggy/Swiggy Instamart declines that also
                # matched "swiggy" (68 total in the DB), instead of showing a
                # narrowed list per the decline-redesign spec (Case 5: several
                # matches remain -> list/narrow, never silently one).
                last_results = tool_context.state.get("last_transaction_results", [])
                sel_merchant = resolve_merchant(
                    selected_transaction.get("transaction_description")
                    or selected_transaction.get("merchant")
                    or ""
                )
                same_merchant = [
                    r for r in last_results
                    if resolve_merchant(
                        r.get("transaction_description") or r.get("merchant") or ""
                    ) == sel_merchant
                ]
                decline_detail_mode = len(same_merchant) == 1

        # ── 9c. Decline routing (redesign) ────────────────────────────────────
        # Governing principle: a specified decline_type restricts output to ONLY
        # that type; an unspecified type lists BOTH as separate labeled groups.
        # Clarification (narrow) is reserved for genuine ambiguity — a
        # merchant/amount lookup with many hits — NOT the default for a browse /
        # type / recency request. Skips when the customer already pinned a single
        # decline (detail from §9b follow-up selection) or asked for "all".
        if (
            intent == "decline"
            and not decline_detail_mode
            and not _wants_full_decline_list(query)
        ):
            dtype = filters.decline_type
            recency_n = _decline_recency_n(query, filters)
            has_lookup = (
                filters.merchant is not None
                or filters.min_amount is not None
                or filters.max_amount is not None
            )

            if recency_n == 1 and dtype is not None:
                # Row 3: type + single-recency → ONE record, auto-select, DETAIL.
                try:
                    recs = fetch_declines_internal(
                        start_date=filters.start_date, end_date=filters.end_date,
                        merchant=filters.merchant, decline_type=dtype, limit=1,
                    )
                except Exception:
                    log.exception("decline recency-detail pre-fetch failed")
                    recs = []
                recs.sort(key=_decline_sort_key, reverse=True)
                if recs:
                    only = recs[0]
                    tool_context.state["last_transaction_results"] = recs[:1]
                    tool_context.state["selected_transaction"] = only
                    selected_transaction = only
                    decline_detail_mode = True
                    decline_type_lock = dtype
                else:
                    decline_type_lock = dtype  # nothing recent of that type → empty list of it

            elif recency_n is not None:
                # Rows 1 & 2 (no type) or type + N>1 → LIST, N PER TYPE.
                decline_type_lock = dtype
                decline_limit_lock = recency_n

            elif has_lookup:
                # Rows 5, 6, 8: specific lookup (merchant/amount). Fetch matching
                # declines (type-scoped when a type was given) and disambiguate.
                # An exact amount extraction ("1434") is a fuzzy charge lookup
                # (±200), matching the tool's own amount semantics; a genuine
                # range ("over 1000") keeps exact min/max bounds.
                exact_amt = (
                    filters.min_amount
                    if (filters.min_amount is not None
                        and filters.min_amount == filters.max_amount)
                    else None
                )
                try:
                    matches = fetch_declines_internal(
                        start_date=filters.start_date, end_date=filters.end_date,
                        merchant=filters.merchant,
                        amount=exact_amt,
                        min_amount=None if exact_amt is not None else filters.min_amount,
                        max_amount=None if exact_amt is not None else filters.max_amount,
                        decline_type=dtype, limit=50,
                    )
                except Exception:
                    log.exception("decline lookup pre-fetch failed; skipping narrow")
                    matches = []
                # Order auth-first then authz, each DESC by date, so the grouped
                # narrow numbering maps straight into transaction_selector.
                auth = sorted((m for m in matches if m.get("decline_type") == "authentication"),
                              key=_decline_sort_key, reverse=True)
                authz = sorted((m for m in matches if m.get("decline_type") == "authorization"),
                               key=_decline_sort_key, reverse=True)
                ordered = auth + authz
                if len(ordered) > 1:
                    tool_context.state["last_transaction_results"] = ordered
                    transition(tool_context, ConversationState.AWAITING_DECLINE_SELECTION)
                    tool_context.state["decline_detail_mode"] = False
                    tool_context.state["decline_type_lock"] = dtype
                    tool_context.state["decline_limit_lock"] = None
                    return {
                        "status": "clarify",
                        "message": _decline_narrow_prompt(ordered, filters.merchant),
                    }
                if len(ordered) == 1:
                    only = ordered[0]
                    tool_context.state["last_transaction_results"] = ordered
                    tool_context.state["selected_transaction"] = only
                    selected_transaction = only
                    decline_detail_mode = True
                    decline_type_lock = only.get("decline_type") or dtype
                else:
                    decline_type_lock = dtype  # 0 matches → empty list (of that type)

            elif dtype is not None:
                # Row 4: type given, no recency, no lookup → LIST that type only.
                decline_type_lock = dtype

            # else: generic browse (no type/recency/lookup) → LIST both groups,
            # no lock (decline_type_lock/decline_limit_lock stay None).

        # Once narrowed to a single decline, pin the filters to that record so
        # detail mode renders exactly one reason (deterministic, not left to the
        # model's tool-arg choice). Also lock that record's type.
        if intent == "decline" and decline_detail_mode and selected_transaction:
            _pin_filters_to_decline(filters, selected_transaction)
            if decline_type_lock is None:
                decline_type_lock = selected_transaction.get("decline_type")

        # Enforce the detail-mode decision deterministically rather than leaving
        # it advisory. detail_mode is a rule ("full reason only after narrowing
        # to one decline"), not a model judgement — decline_summary_tool reads
        # this key and ignores whatever the model passed. Written every turn
        # (False for non-decline) so a stale True never leaks forward. The
        # decline_type / limit locks are written the same way for the same reason.
        tool_context.state["decline_detail_mode"] = decline_detail_mode
        tool_context.state["decline_type_lock"] = decline_type_lock
        tool_context.state["decline_limit_lock"] = decline_limit_lock

        # ── 10. Inquire default date range ────────────────────────────────────
        # Only apply a date default when the query has NO date range at all.
        # Critically: when merchant or category IS provided, do NOT impose
        # any date window — "show my amazon transactions" means ALL amazon
        # transactions, not just the last 30 days. The 30-day window was
        # silently hiding 111 of 114 Amazon records.
        #
        # When there is truly no filter at all (bare "show my transactions"),
        # use the full DB history (1 year back) so the user sees meaningful
        # data rather than an arbitrary 30-day slice.
        if (
            intent == "inquire"
            and filters.start_date is None
            and filters.end_date is None
        ):
            has_other_filter = (
                filters.merchant is not None
                or filters.merchants is not None
                or filters.category is not None
                or filters.min_amount is not None
                or filters.max_amount is not None
                or filters.transaction_type is not None
            )
            if not has_other_filter:
                # No filter at all — default to full DB history (1 year)
                filters.start_date = (
                    date.today() - timedelta(days=365)
                ).isoformat()
                filters.end_date = date.today().isoformat()
                # Bug 2: this date range came from the pipeline's own
                # fallback, not from anything the customer said — so it
                # must NOT count as a "specific" query for display-cap
                # purposes.
                filters._date_is_default = True
            # If has_other_filter: leave start_date/end_date as None so SQL
            # has no date WHERE clause and returns all matching records.

        # ── 10b. Inquire specificity flag (Bug 2) ───────────────────────────────
        # True whenever the customer gave the pipeline something concrete to
        # narrow by — an explicit date range, merchant, category, amount
        # range, or an explicit count. False only for genuinely open-ended
        # queries ("show my transactions"), which get the DISPLAY_CAP.
        is_specific_query = bool(
            intent == "inquire"
            and (
                (
                    filters.start_date is not None
                    and filters.end_date is not None
                    and not filters._date_is_default
                )
                or filters.merchant is not None
                or filters.merchants is not None
                or filters.category is not None
                or filters.min_amount is not None
                or filters.max_amount is not None
                or filters.limit is not None
            )
        )

        _clear_pending(tool_context)

        # Every decline turn — LIST (rows 1/2/4 + generic) AND DETAIL alike —
        # re-arms the selection window so the NEXT turn stays in the decline
        # flow and transaction_selector resolves against the rows
        # decline_summary_tool wrote to last_transaction_results. A genuine
        # topic change still releases it via _detect_intent_switch.
        #
        # Task 1 state-machine fix: DETAIL turns used to be excluded here
        # ("selection already made, nothing left to narrow"). That was the
        # root cause of a real bug — last_transaction_results still holds
        # the FULL original list even after narrowing to one record for
        # detail, so a customer asking about a DIFFERENT entry from that
        # same list right after ("first one?", "what about the second one")
        # is a completely ordinary follow-up, not a new conversation. With
        # the window cleared, that bare/ambiguous follow-up had nothing to
        # stay armed against and fell through to a fresh intent
        # reclassification — observed live misrouting "first one?" to
        # dispute after "why did the last one decline" had just shown Ajio
        # ₹21,733.68. See tests/test_state_machine_transitions.py.
        # Narrow turns (which returned early with the window already set via
        # transition() above) are unaffected either way.
        if intent == "decline":
            transition(tool_context, ConversationState.AWAITING_DECLINE_SELECTION)

        # ── 12. Compose tool-selection prompt ────────────────────────────────
        # The model receives all tool rules and chooses the tool itself. The
        # deterministic pipeline only provides advisory intent/filter context.
        parts = get_prompt_parts(intent)
        composed = build_composed_prompt(intent)
        tool_context.state["composed_system_prompt"] = composed
        tool_context.state["composed_prompt_parts"] = parts
        tool_context.state["current_intent"] = intent

        # Clear selected_transaction on fresh inquire so it doesn't bleed
        # into a later dispute flow from a different context.
        if intent == "inquire":
            tool_context.state["selected_transaction"] = None

        # ── 13. Return filters + guidance to Gemini ───────────────────────────
        ready_result = {
            "status": "ready",
            "detected_intent": intent,
            "intent_confidence": round(prediction["confidence"], 4),
            "intent_tier": prediction.get("decision"),
            "filters": {
                "start_date":       filters.start_date,
                "end_date":         filters.end_date,
                "merchant":         filters.merchant,
                "merchants":        filters.merchants,
                "category":         filters.category,
                "transaction_type": filters.transaction_type,
                "decline_type":     filters.decline_type,
                "min_amount":       filters.min_amount,
                "max_amount":       filters.max_amount,
                "sort_by":          filters.sort_by,
                "sort_order":       filters.sort_order,
                "limit":            filters.limit,
                # KI-2: per-merchant-scoped clauses (set only when the fast
                # extractor detected 2+ merchants with genuinely different
                # date/amount scopes). Was silently dropped here before —
                # merchant/merchants are None on a clause-carrying result
                # (see _try_clause_split), so omitting this key left the
                # model with no merchant information at all for the turn.
                "clauses": (
                    [
                        {
                            "merchant": c.merchant,
                            "start_date": c.start_date,
                            "end_date": c.end_date,
                            "min_amount": c.min_amount,
                            "max_amount": c.max_amount,
                        }
                        for c in filters.clauses
                    ]
                    if filters.clauses else None
                ),
            },
            "is_specific_query": is_specific_query,
            "detail_mode": decline_detail_mode,
            "routing_guidance": (
                "Resolved deterministic context for this turn. Use as advisory data."
            ),
        }

        if intent == "dispute" and selected_transaction:
            # Expose the RESOLVED merchant here, never the raw city-suffixed
            # description. get_auth_trans_details runs
            # LOWER(merchant_name) LIKE %merchant% against merchant_details,
            # whose merchant_name has no city ("Amazon India"). If the model
            # picked the raw "AMAZON INDIA BANGALORE" out of this block for
            # the tool call, the LIKE could never match and enrichment
            # silently reported "not found". Both merchant values the model
            # can see (filters.merchant and this one) are now canonical, so
            # the lookup works whichever it uses.
            ready_result["selected_transaction"] = {
                "transaction_date": selected_transaction.get("transaction_date"),
                "merchant": resolve_merchant(
                    selected_transaction.get("transaction_description")
                    or selected_transaction.get("merchant")
                ),
                "amount": selected_transaction.get("amount"),
            }

        # ── Dispute opening turn -> arm the Step-3 window ─────────────────────
        # This IS the turn that asks "does this look right, or do you not
        # recognise this charge?". Store the dispute context and mark that the
        # NEXT turn is the customer's answer, so it routes to Step 3 instead of
        # re-entering the pipeline as a brand-new (target-less) dispute. (P2)
        if intent == "dispute":
            transition(
                tool_context,
                ConversationState.AWAITING_DISPUTE_CONFIRMATION,
                dispute_context={
                    "merchant": filters.merchant
                    or (ready_result.get("selected_transaction") or {}).get("merchant"),
                    "dispute_url": DISPUTE_URL,
                    "selected_transaction": ready_result.get("selected_transaction"),
                },
            )

        # Gemini is no longer invoked to obtain this payload as a tool
        # response — it now reaches the model via get_dynamic_instruction,
        # which reads this same key out of state on the model's first call
        # this turn.
        tool_context.state["pipeline_result"] = ready_result

        # ── 14. Optional evidence trace (item 12) ─────────────────────────────
        # Serializes only data already computed above. Response stage is
        # reported as "python-templated" here because inquiry/decline/
        # dispute-opening replies are rendered in Python (no final model
        # call); api.py refines it with the tool the model actually selected.
        if trace_on:
            tool_context.state["pipeline_trace"] = {
                "intent": {
                    "value": intent,
                    "tier": prediction.get("decision"),
                    "confidence": round(prediction.get("confidence", 0.0), 4),
                    "margin": (
                        round(prediction["margin"], 4)
                        if prediction.get("margin") is not None else None
                    ),
                    "agreement": (
                        round(prediction["agreement"], 4)
                        if prediction.get("agreement") is not None else None
                    ),
                    "runner_up": prediction.get("runner_up"),
                },
                "extraction": {
                    "source": param_trace.get("source"),
                    "fast_path": param_trace.get("fast_path"),
                    "filters": ready_result["filters"],
                    "is_specific_query": is_specific_query,
                    "detail_mode": decline_detail_mode,
                },
                "timings_ms": {
                    "intent": intent_ms,
                    "params": params_ms,
                },
                "response_stage": "python-templated",
            }

        return ready_result

    except ToolValidationError as err:
        return {
            "status": "validation_error",
            "code": err.code,
            "message": err.message,
            "retryable": True,
        }

    except (ValueError, RuntimeError) as error:
        # The expected, documented failure shape once BOTH the partial and
        # full extraction retry budgets are exhausted (bad/truncated JSON
        # from the model, or a transient network error) -- a known,
        # already-tracked reliability gap (see DECISIONS.md), not a
        # surprise. One concise line, not a full traceback, so a genuinely
        # novel failure below doesn't get lost in the noise.
        logging.getLogger(__name__).warning(
            "run_pre_pipeline extraction failed for query=%r (%s: %s) -- "
            "returning generic apology",
            query, error.__class__.__name__, str(error)[:150],
        )
        return {
            "status": "error",
            "message": GENERIC_APOLOGY_MESSAGE,
            "retryable": True,
        }

    except Exception:
        # Anything else here is genuinely unexpected -- keep the full
        # traceback.
        logging.getLogger(__name__).exception(
            "Unhandled error in run_pre_pipeline for query=%r", query
        )
        return {
            "status": "error",
            "message": GENERIC_APOLOGY_MESSAGE,
            "retryable": True,
        }


# ---------------------------------------------------------------------------
# Standalone invocation (no ADK ToolContext / model turn involved)
# ---------------------------------------------------------------------------

class _StateOnlyContext:
    """
    Minimal ToolContext stand-in for driving run_pre_pipeline outside of a
    real tool call.

    run_pre_pipeline only ever touches `tool_context.state`, so this only
    needs to expose that one attribute. `state` must behave like ADK's
    google.adk.sessions.state.State (no .pop(), get/set/contains/setdefault
    only) since run_pre_pipeline relies on that exact interface.
    """

    def __init__(self, state: State) -> None:
        self.state = state


def run_pre_pipeline_for_session(query: str, session: Session) -> tuple[dict, dict]:
    """
    Runs run_pre_pipeline deterministically against a live ADK session,
    before the model is ever invoked for this turn.

    `session.state` is read-through, so pending_intent / awaiting_selection /
    last_transaction_results etc. from prior turns are visible exactly as
    they would be inside a real ToolContext. Every key the pipeline writes
    is captured into the returned delta dict (never mutated in place on the
    caller's `session` object beyond this call) — the caller is responsible
    for persisting that delta via the session_service (either by passing it
    to Runner.run_async(state_delta=...), or by attaching it to a manually
    constructed Event's EventActions.state_delta and calling
    session_service.append_event()). Session.state on InMemorySessionService
    is only ever a fetched copy; mutating it directly does not persist.

    Returns:
        (result, state_delta) — result is run_pre_pipeline's normal return
        dict; state_delta contains exactly the state keys this call wrote.
    """
    delta: dict = {}
    state = State(value=session.state, delta=delta)
    result = run_pre_pipeline(query=query, tool_context=_StateOnlyContext(state))
    return result, delta


SHORT_CIRCUIT_STATUSES = frozenset({"clarify", "cancelled", "closed", "error", "validation_error"})


async def run_pre_pipeline_turn(
    session_service,
    app_name: str,
    user_id: str,
    session_id: str,
    query: str,
    message,
    reply_author: str = "transaction_agent",
) -> tuple[str | None, dict]:
    """
    Runs run_pre_pipeline deterministically, before the model is invoked
    for this turn. Shared by api.py and main.py so both entrypoints persist
    state and short-circuit identically.

    Returns (reply, state_delta):
      - reply is not None  → status was clarify/cancelled/error/
        validation_error. This text IS the full turn's reply. Both the
        pipeline's state changes and the user/reply exchange have already
        been persisted via session_service.append_event — the caller must
        NOT invoke the model for this turn.
      - reply is None       → status was "ready". The caller must pass
        state_delta into Runner.run_async(state_delta=...) so it lands in
        the same event as the user's message, before the model is invoked.
        This is what lets get_dynamic_instruction see composed_system_prompt
        and pipeline_result on the model's first call this turn.
    """
    from google.adk.events import Event, EventActions
    from google.genai import types

    session = await session_service.get_session(
        app_name=app_name, user_id=user_id, session_id=session_id,
    )
    result, delta = run_pre_pipeline_for_session(query=query, session=session)

    if result["status"] not in SHORT_CIRCUIT_STATUSES:
        return None, delta

    if result.get("reset_session"):
        # A cancel/clear/farewell phrase wiped CANCEL_CLEAR_DEFAULTS above,
        # but that only resets our own pipeline bookkeeping keys -- the
        # ADK session's event log (the actual conversation history the
        # model sees on every future turn) is untouched by a state delta.
        # Recreate the session under the SAME session_id so callers' own
        # session_id -> adk_session_id mapping (api.py's `_sessions`,
        # main.py's equivalent) needs no changes, but the model genuinely
        # starts from zero history next turn -- not just zeroed bookkeeping
        # state riding on top of a transcript that still remembers
        # everything said before "clear".
        await session_service.delete_session(
            app_name=app_name, user_id=user_id, session_id=session_id,
        )
        session = await session_service.create_session(
            app_name=app_name, user_id=user_id, session_id=session_id,
        )

    invocation_id = str(uuid.uuid4())
    user_event = Event(
        invocation_id=invocation_id,
        author="user",
        content=message,
        actions=EventActions(state_delta=delta) if delta else EventActions(),
    )
    await session_service.append_event(session=session, event=user_event)

    reply_text = result["message"]
    reply_event = Event(
        invocation_id=invocation_id,
        author=reply_author,
        content=types.Content(role="model", parts=[types.Part(text=reply_text)]),
    )
    await session_service.append_event(session=session, event=reply_event)

    return reply_text, delta
