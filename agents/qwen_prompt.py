"""
Qwen-specific prompt composition for the merged extraction + tool-selection
call (ONE model call per turn, unlike Sarvam's two-call flow — see
DECISIONS.md and prompts/qwen/TODO.md). Assembles, in order:

  prompts/qwen/base_prompt.txt                    (always)
  + intent-specific section                       (always)
  + intent_confidence_module.txt                   (only if RAG tier isn't
                                                      effectively DIRECT)
  + date_normalization_module.txt                  (only if a date field is
                                                      STILL MISSING)
  + ALREADY RESOLVED / STILL MISSING / CUSTOMER MESSAGE block
    -- or, on a dispute Step-3 confirmation-only turn, confirmation_only_
       module.txt instead of the block above (no tool call expected, so
       there is nothing to resolve/extract this turn).

`compose_qwen_prompt` returns (prompt_text, trace) — trace records exactly
which modules were included, for correlating a specific test failure with
"was the date module missing when it shouldn't have been" during Step 5
testing (see the task brief).

Reuses prompts/intents/{transaction,decline,dispute}_prompt.txt for the
intent-specific section -- deliberately NOT prompts/{transaction,decline,
dispute}_prompt.txt (those paths do not exist on disk). agents/pipeline.py's
own INTENT_PROMPT_FILES points at the latter and silently gets "" back from
_load_prompt() for every intent (path.exists() is False) -- a pre-existing
latent bug that currently makes Sarvam's tool-selection call receive NO
intent-specific section at all. Confirmed by inspection, not fixed here:
out of scope for this task (changing shared pipeline.py's Sarvam/Gemini
prompt composition was not asked for and isn't touched), flagged in
DECISIONS.md instead of silently patched.
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

from formatters.common import fmt_amount, fmt_date
from tools.get_auth_trans_details import DISPUTE_URL

QWEN_PROMPTS_DIR = Path("prompts") / "qwen"
INTENTS_DIR = Path("prompts") / "intents"

# NOTE: this used to also be read by agents/backends/qwen_llm.py as a
# substring check against the composed prompt, to detect "is this turn
# confirmation-only". That was WRONG and caused a live false-positive
# incident -- base_prompt.txt's own RULE 0 text and its "CONFIRMATION-ONLY
# TURNS" section (present on EVERY turn) both contain this exact
# substring, so the check fired unconditionally on every turn, not just
# confirmation-only ones. qwen_llm.py now uses a request-scoped
# contextvars.ContextVar instead (set by agents/agent.py's get_instruction
# from this function's own trace["confirmation_only_module"], the actual
# source of truth) -- see qwen_llm.py's Decision 6. Kept here only as a
# human-readable label for the module's heading text, no longer used for
# any control-flow decision anywhere.
CONFIRMATION_ONLY_MARKER = "CONFIRMATION-ONLY TURN"

# ---------------------------------------------------------------------------
# Deterministic confirmation-only reply (no model call, Qwen-only)
# ---------------------------------------------------------------------------
# Qwen failed this exact turn type 5 times in a row across multiple prompt
# variants and output formats (see qwen_llm.py's Decisions 4-6 -- an entire
# escalating series of prompt/parsing mitigations that still didn't hold).
# A yes/no interpretation doesn't need an LLM at all, and this pipeline is
# already deterministic-first everywhere else (RAG intent tier, parameter
# extraction, transaction narrowing all resolve in plain Python before any
# model call) -- this closes the one remaining turn type that wasn't. Scoped
# to the Qwen backend specifically: Sarvam has NOT shown this failure mode
# (verified live, see DECISIONS.md's 2026-08-06 entry) and its model-routed
# Step 3 handles cases this simple keyword list deliberately doesn't (e.g.
# "wrong merchant, it's actually X") -- changing that working behavior was
# not asked for and isn't touched here.
_CONFIRM_WORDS = frozenset({"yes", "yeah", "yep", "sure", "correct", "right"})
_DENY_WORDS = frozenset({"no", "nah", "nope", "wrong"})
_DENY_PHRASES = ("not me",)

_UNCLEAR_REPLY = "Just to confirm — do you recognize this transaction? Please answer yes or no."


_NEGATION_TOKENS = frozenset({"not", "never"})


def classify_confirmation_reply(text: str) -> str:
    """Deterministic yes/no/unclear classification of a dispute Step-3 reply.

    Returns "confirm", "deny", or "unclear". Word-boundary matching against a
    fixed keyword set (plus the two-word phrase "not me" for denial) -- no
    model, no fuzzy matching. If BOTH a confirm and a deny signal appear in
    the same message (e.g. a customer typo or a genuinely mixed reply), this
    deliberately does NOT guess which one wins -- "unclear" is the safer
    default for a banking dispute flow than silently picking a side.

    A confirm word immediately preceded by a negation ("not sure", "not
    right", "never mind" -- or a contraction ending "n't", e.g. "wasn't
    right") is NOT counted as a confirm signal -- caught live: "hmm not sure
    let me think" was misclassified "confirm" by a plain keyword-set check
    ("sure" is a confirm word) despite the customer expressing uncertainty,
    not agreement. Such a reply forces "unclear" (the direct re-ask) rather
    than silently flipping to "deny" either -- "not sure" isn't a denial of
    recognizing the transaction, it's genuine uncertainty, and telling the
    customer "since you don't recognise it, here's the dispute link" would be
    just as wrong as telling them "thanks for confirming".
    """
    lowered = (text or "").lower().strip()
    if any(p in lowered for p in _DENY_PHRASES):
        return "deny"

    tokens = [t for t in re.split(r"[^a-z']+", lowered) if t]
    negation_positions = {
        i for i, t in enumerate(tokens)
        if t in _NEGATION_TOKENS or t.endswith("n't")
    }

    confirm_hit = deny_hit = negated_confirm_hit = False
    for i, t in enumerate(tokens):
        negated = (i - 1) in negation_positions
        if t in _CONFIRM_WORDS:
            negated_confirm_hit = negated_confirm_hit or negated
            confirm_hit = confirm_hit or not negated
        elif t in _DENY_WORDS:
            deny_hit = True

    if negated_confirm_hit:
        return "unclear"
    if confirm_hit and not deny_hit:
        return "confirm"
    if deny_hit and not confirm_hit:
        return "deny"
    return "unclear"


def compose_confirmation_reply(classification: str, dispute_context: dict[str, Any]) -> str:
    """Render the final customer-facing text for a dispute Step-3 reply,
    given classify_confirmation_reply's verdict. Mirrors the phrasing the
    model was previously instructed to produce (prompts/qwen/
    confirmation_only_module.txt / prompts/intents/dispute_prompt.txt Step 3)
    so the customer-visible behavior is unchanged, only how it's produced."""
    merchant = dispute_context.get("merchant") or "this"
    selected = dispute_context.get("selected_transaction") or {}
    amount = selected.get("amount")
    txn_date = selected.get("transaction_date")
    if amount is not None and txn_date:
        charge_desc = f"{fmt_amount(amount)} {merchant} charge from {fmt_date(txn_date)}"
    else:
        charge_desc = f"{merchant} charge"

    if classification == "deny":
        dispute_url = dispute_context.get("dispute_url") or DISPUTE_URL
        return (
            f"Since you don't recognise the {charge_desc}, you can file a dispute "
            f"using the official form:\n\n{dispute_url}\n\n"
            "If you need any further assistance, just let me know."
        )
    if classification == "confirm":
        return (
            f"Thanks for confirming the {charge_desc} is yours — glad that's sorted! "
            "Let me know if there's anything else I can help with."
        )
    return _UNCLEAR_REPLY

_INTENT_FILES: dict[str, Path] = {
    "inquire": INTENTS_DIR / "transaction_prompt.txt",
    "decline": INTENTS_DIR / "decline_prompt.txt",
    "dispute": INTENTS_DIR / "dispute_prompt.txt",
}

# Which ALREADY RESOLVED / STILL MISSING fields are relevant to each
# intent's tool -- scoped per-tool so a turn's block never lists a field
# that turn's tool doesn't even accept. Mirrors the real tool signatures
# (tools/enrich_transactions.py, tools/decline_summary_tool.py,
# tools/get_auth_trans_details.py), excluding tool_context and fields the
# pipeline locks unconditionally rather than the model choosing
# (decline's detail_mode; is_specific_query is a query-shape judgement,
# not extracted data).
_TOOL_FIELDS_BY_INTENT: dict[str, tuple[str, ...]] = {
    "inquire": (
        "merchant", "merchants", "category", "transaction_type",
        "start_date", "end_date", "min_amount", "max_amount",
        "exclude_merchants", "exclude_categories", "sort_by", "sort_order",
        "limit",
    ),
    "decline": (
        "start_date", "end_date", "merchant", "min_amount", "max_amount",
        "decline_type", "limit",
    ),
    "dispute": ("merchant",),
}

# Fields RULE 3 says `clauses` supersedes entirely once resolved -- these
# are moot (neither resolved nor missing) whenever filters.clauses is set.
_CLAUSE_SUPERSEDED_FIELDS = frozenset(
    {"merchant", "merchants", "start_date", "end_date", "min_amount", "max_amount"}
)

_DATE_FIELDS = frozenset({"start_date", "end_date"})


def _load(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip() if path.exists() else ""


def render_resolved_missing_block(
    filters: dict[str, Any], intent: str, query: str,
) -> tuple[str, bool]:
    """Render the ALREADY RESOLVED / STILL MISSING / CUSTOMER MESSAGE block.

    Render logic (per the retired resolved_missing_block_template.md spec):
      - nothing resolved at all -> omit ALREADY RESOLVED entirely (its
        absence IS the "nothing locked yet" signal, not an empty block).
      - some fields resolved, some missing -> render both sections.
      - every field this intent's tool accepts is already resolved ->
        render only ALREADY RESOLVED, omit STILL MISSING (nothing left to
        extract -- this turn's only job is intent/tool selection).

    Returns (block_text, has_missing_date_field). The second value is
    computed here, not re-derived separately by the caller, so the
    "does STILL MISSING include a date field" check that gates
    date_normalization_module.txt can't drift out of sync with what this
    function actually put in the block.
    """
    tool_fields = _TOOL_FIELDS_BY_INTENT.get(intent, ())
    clauses = filters.get("clauses") or None

    resolved: dict[str, Any] = {}
    missing: list[str] = []

    for field in tool_fields:
        if clauses and field in _CLAUSE_SUPERSEDED_FIELDS:
            # RULE 3: a resolved `clauses` split supersedes the flat
            # per-merchant/date/amount fields entirely -- they are not
            # "still missing", they're moot given the clause structure.
            continue
        value = filters.get(field)
        if value is not None:
            resolved[field] = value
        else:
            missing.append(field)

    if clauses:
        resolved["clauses"] = clauses

    has_missing_date_field = any(f in _DATE_FIELDS for f in missing)

    parts: list[str] = []
    if resolved:
        parts.append(
            "===============================================================================\n"
            "ALREADY RESOLVED — copy these exactly, you may not modify or reinterpret\n"
            "any value below. This is not a suggestion or a starting point, it is\n"
            "locked data.\n"
            "===============================================================================\n"
            + json.dumps(resolved, indent=2, default=str)
        )
    if missing:
        parts.append(
            "===============================================================================\n"
            "STILL MISSING — extract ONLY these fields from the customer's message\n"
            "below. Do not populate any field not listed here.\n"
            "===============================================================================\n"
            + ", ".join(missing)
        )
    parts.append(
        "===============================================================================\n"
        "CUSTOMER MESSAGE\n"
        "===============================================================================\n"
        + query
    )
    return "\n\n".join(parts), has_missing_date_field


def compose_qwen_prompt(
    *,
    intent: str,
    query: str,
    filters: dict[str, Any],
    detected_intent: str | None,
    confidence_tier: str | None,
    is_confirmation_only: bool,
) -> tuple[str, dict[str, Any]]:
    """Build the full Qwen system prompt for this turn. Returns (prompt,
    trace) -- trace records which optional modules were included, logged
    by the caller on every real call during Step 5 testing."""
    trace: dict[str, Any] = {
        "intent_section": intent,
        "confirmation_only_module": False,
        "current_turn_data": False,
        "intent_confidence_module": False,
        "date_normalization_module": False,
        "resolved_missing_block": False,
    }

    sections = [_load(QWEN_PROMPTS_DIR / "base_prompt.txt")]

    intent_path = _INTENT_FILES.get(intent)
    if intent_path is not None:
        intent_text = _load(intent_path)
        if intent_text:
            sections.append(intent_text)

    if is_confirmation_only:
        # confirmation_only_module.txt itself says not to also extract or
        # resolve any other field this turn -- no resolved/missing block,
        # no date/intent-confidence modules either.
        #
        # PREPENDED, not appended: live testing showed the model still
        # attempting a tool call on this turn type even with the module
        # present at the end of the prompt. Putting the override at the
        # very top -- before base_prompt.txt's RULE 0 ("every turn ends in
        # a tool call") and its tool-schema priming -- gives it primacy
        # instead of competing with everything the model reads first.
        module_text = _load(QWEN_PROMPTS_DIR / "confirmation_only_module.txt")
        sections = [module_text] + sections
        trace["confirmation_only_module"] = True
        return "\n\n".join(s for s in sections if s), trace

    # "EXECUTE" is the synthetic tier agents/pipeline.py's mid-flow
    # continuation path uses (confidence=1.0, not a real RAG score) when
    # staying in an already-established intent -- treated like DIRECT
    # (skip the module) since there is no genuine RAG-tier uncertainty to
    # weigh against the customer's wording here, just "keep going".
    if confidence_tier not in ("DIRECT", "EXECUTE"):
        module = _load(QWEN_PROMPTS_DIR / "intent_confidence_module.txt")
        module = module.replace("{DETECTED_INTENT}", detected_intent or "unknown")
        module = module.replace("{CONFIDENCE_TIER}", confidence_tier or "unknown")
        sections.append(module)
        trace["intent_confidence_module"] = True

    # Restores the exact literal line scripts/build_sft_format.py's
    # 1b_multiturn context block put in every tool-calling training example
    # ("CURRENT TURN DATA\nintent: {conv['intent']}\n") -- checkpoint-1008's
    # LoRA was trained to key its {"tool", "args"} choice off this specific
    # substring (174 get_auth_trans_details / 70 decline_summary_tool
    # training targets, all under this exact line), and this composer never
    # rendered it at all, in any form, on DIRECT-tier turns (the
    # intent_confidence_module's paraphrase only appears below LLM tier).
    # Confirmed live as the dispute tool-selection root cause -- see
    # DECISIONS.md. Unconditional and intent-agnostic, same as training: no
    # change to which tools are shown, their order, or how responses are
    # parsed.
    sections.append(f"CURRENT TURN DATA\nintent: {intent}")
    trace["current_turn_data"] = True

    block, has_missing_date = render_resolved_missing_block(filters, intent, query)

    if has_missing_date:
        module = _load(QWEN_PROMPTS_DIR / "date_normalization_module.txt")
        module = module.replace("{TODAY_DATE}", date.today().isoformat())
        sections.append(module)
        trace["date_normalization_module"] = True

    sections.append(block)
    trace["resolved_missing_block"] = True

    return "\n\n".join(s for s in sections if s), trace


def get_qwen_instruction(tool_context) -> tuple[str, dict[str, Any]]:
    """Entry point for agents/agent.py's instruction callback when
    MODEL_BACKEND == "qwen". Reads pipeline_result + last_query_text off
    tool_context.state (both written by agents/pipeline.py) and returns
    (prompt, trace).

    trace["deterministic_confirmation_reply"] is the exact customer-facing
    text agents/agent.py should hand to qwen_llm.py to skip the model call
    entirely on a confirmation-only turn (keyword-matched from the raw
    customer reply, not derived from the composed prompt below -- see
    classify_confirmation_reply/compose_confirmation_reply). Always a
    non-empty string when is_confirmation_only is True (falls back to the
    "unclear" re-ask text rather than ever leaving this None), so the
    prompt/trace this function still composes for that turn is unused by
    design once the caller acts on this key -- kept anyway since it's cheap
    and harmless, and useful if the deterministic path is ever bypassed.
    """
    pipeline_result = tool_context.state.get("pipeline_result") or {}
    is_confirmation_only = pipeline_result.get("dispute_step") == 3

    query = (
        pipeline_result.get("customer_reply")
        if is_confirmation_only
        else tool_context.state.get("last_query_text")
    ) or ""

    prompt, trace = compose_qwen_prompt(
        intent=pipeline_result.get("detected_intent") or "",
        query=query,
        filters=pipeline_result.get("filters") or {},
        detected_intent=pipeline_result.get("detected_intent"),
        confidence_tier=pipeline_result.get("intent_tier"),
        is_confirmation_only=is_confirmation_only,
    )

    trace["deterministic_confirmation_reply"] = None
    if is_confirmation_only:
        dispute_context = pipeline_result.get("dispute_context") or {}
        classification = classify_confirmation_reply(query)
        trace["deterministic_confirmation_reply"] = compose_confirmation_reply(
            classification, dispute_context
        )
        trace["confirmation_reply_classification"] = classification

    return prompt, trace
