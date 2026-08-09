from google.adk.agents import Agent
from google.adk.models import Gemini
from google.genai import types

import os
import time
import logging
from datetime import date

log = logging.getLogger(__name__)

from agents.pipeline import get_dynamic_instruction, GENERIC_APOLOGY_MESSAGE
from agents.backends.sarvam_llm import SarvamLlm
from agents.backends.qwen_llm import (
    QwenLlm,
    confirmation_only_turn as _qwen_confirmation_only_turn,
    deterministic_confirmation_reply as _qwen_deterministic_confirmation_reply,
)
from agents.qwen_prompt import get_qwen_instruction
from extractors.merchant_resolver import resolve_merchant, KNOWN_MERCHANTS
from extractors.parameter_extractor import date_looks_hallucinated
from tools.enrich_transactions import enrich_transactions
from tools.decline_summary_tool import decline_summary_tool
from tools.get_auth_trans_details import get_auth_trans_details


# Tools whose date arguments the deterministic pre-pipeline owns. When the
# pipeline (fast_param_extractor Layer-1 regex, or the Gemini param-extraction
# fallback — both deterministic given today's date) has already resolved
# start_date/end_date, the tool-selection model's own date guesses are
# authoritatively overridden by those values. Scope is only for tools that
# actually accept dates: enrich_transactions and decline_summary_tool both
# take start_date/end_date and are where relative-date arithmetic ("last
# month") is a known model weakness.
_PIPELINE_DATE_AUTHORITATIVE_TOOLS = {"enrich_transactions", "decline_summary_tool"}
_PIPELINE_DATE_FIELDS = ("start_date", "end_date")

# Extends the same authority pattern to every OTHER field the pipeline
# resolved deterministically this turn, per tool (only fields that tool
# actually accepts). Previously these stayed advisory on the theory that
# "some passing cases rely on the model correcting pipeline output" — no
# such case was ever found in the eval sets, and the theory was actively
# wrong: it let a weak backend's hallucinated argument silently override a
# filter the pipeline had already gotten right (see
# _MERCHANT_VALIDATION_TOOLS below for the concrete failure this caused).
#
# decline_type is deliberately NOT listed here even though decline_summary_
# tool accepts it: it already has its own, more nuanced tool-internal
# enforcement via tool_context.state["decline_type_lock"] / "decline_limit_
# lock" / "decline_detail_mode" (set unconditionally every decline turn in
# agents/pipeline.py, read at the top of tools/decline_summary_tool.py). That
# mechanism additionally accounts for detail-mode narrowing (a decline_type
# sometimes gets inferred from the single selected transaction, not just
# filters.decline_type); duplicating it here would only risk the two
# disagreeing. decline_summary_tool's `amount` field is also NOT listed: it
# is a single near-match value (`ABS(amount - X) < 200`), not a range, and
# TransactionFilters/pipeline_result never resolves a matching single-amount
# value for decline queries (only min_amount/max_amount exist, which this
# tool doesn't accept) — there is nothing for the pipeline to hand over here.
_PIPELINE_FIELD_AUTHORITATIVE_TOOLS: dict[str, tuple[str, ...]] = {
    "enrich_transactions": (
        "merchant", "merchants", "category", "transaction_type",
        "min_amount", "max_amount",
    ),
    "decline_summary_tool": ("merchant",),
}

# "show my dining transactions" is the case that motivated this: the
# pipeline correctly resolves category=["Food & Dining"] (forced above) but
# never resolves a merchant for a category-only query, so the plain
# "resolved -> force" rule can't touch a hallucinated merchant="Dining"
# riding alongside it (a weak backend conflating the category keyword with a
# merchant name, confirmed live on Qwen). Whenever the pipeline resolved NO
# merchant this turn, the model's own merchant guess is instead validated
# through the same resolve_merchant()/KNOWN_MERCHANTS gate normalize_
# response() already applies on the extraction path (extractors/
# parameter_extractor.py) — if it doesn't resolve to a real DB merchant, it's
# cleared rather than sent to SQL as a silently-zero-matching LIKE filter.
# get_auth_trans_details is deliberately excluded: its `merchant` is a
# required arg specifically for looking up an "unrecognized" merchant, the
# one case where legitimately not being in KNOWN_MERCHANTS yet is expected —
# clearing it there would break the tool outright.
_MERCHANT_VALIDATION_TOOLS = {"enrich_transactions", "decline_summary_tool"}

# Same shape of problem as the merchant guard above, found live while
# verifying it: when the pipeline resolved no transaction_type this turn
# (Pass 2 has nothing to force), a weak backend may pass a synonym ("debit"/
# "credit") instead of the tool's actual enum ("Dr"/"Cr") — confirmed live on
# Qwen for "show my dining transactions" (transaction_type=None on the
# pipeline side, "debit" on the model's call). enrich_transactions.
# validate_inputs() rejects anything outside {"Dr","Cr"} outright, so this
# silently failed the whole turn with a validation_error. Mirrors the exact
# synonym map extractors/parameter_extractor.py's normalize_response()
# already uses on the extraction path; only enrich_transactions accepts this
# field (decline_summary_tool has no transaction_type arg).
_TRANSACTION_TYPE_SYNONYMS = {"debit": "Dr", "dr": "Dr", "credit": "Cr", "cr": "Cr"}
_VALID_TRANSACTION_TYPES = {"Dr", "Cr"}

# get_auth_trans_details (dispute) takes no date args so it's never in
# _PIPELINE_DATE_AUTHORITATIVE_TOOLS, but its `merchant` still needs
# authority: the pipeline already resolves a canonical merchant name for the
# dispute turn (agents/pipeline.py's ready_result["selected_transaction"] /
# dispute_context construction) specifically because the raw city-suffixed
# transaction_description ("AMAZON INDIA BANGALORE") fails this tool's LIKE
# match against merchant_details.merchant_name ("Amazon India"). Confirmed
# live: a weak backend has picked the raw description over the canonical
# value it was also given in prompt context.
_DISPUTE_MERCHANT_TOOL = "get_auth_trans_details"


def _override_clause_fields(args_clauses, pipeline_clauses):
    """Overwrite each arg clause's merchant/start_date/end_date/min_amount/
    max_amount with the matching pipeline-resolved clause's values (KI-2
    per-merchant scoping). Covers every field FilterClause actually has —
    there is no per-clause category/transaction_type (those apply query-wide,
    see build_query's _build_clause_group).

    Matched by merchant name (case-insensitive) first, since that is the
    stable identity of a clause; falls back to positional index if no
    merchant match is found (e.g. the model paraphrased the merchant name).
    A clause the pipeline didn't resolve a given field for, or couldn't match
    at all, is left untouched for that field — this only overrides fields the
    pipeline actually resolved, same as the flat-field behavior above.
    """
    changed = False
    _CLAUSE_FIELDS = ("merchant", "start_date", "end_date", "min_amount", "max_amount")
    for i, ac in enumerate(args_clauses):
        if not isinstance(ac, dict):
            continue
        pc = None
        ac_merchant = (ac.get("merchant") or "").strip().lower()
        if ac_merchant:
            pc = next(
                (c for c in pipeline_clauses
                 if isinstance(c, dict)
                 and (c.get("merchant") or "").strip().lower() == ac_merchant),
                None,
            )
        if pc is None and i < len(pipeline_clauses) and isinstance(pipeline_clauses[i], dict):
            pc = pipeline_clauses[i]
        if pc is None:
            continue
        for field in _CLAUSE_FIELDS:
            value = pc.get(field)
            if value is not None and ac.get(field) != value:
                log.info("pipeline clause field authority: clause[%d].%s %r -> %r",
                         i, field, ac.get(field), value)
                ac[field] = value
                changed = True
    return changed

def pipeline_authority_callback(callback_context, llm_response):
    """after_model_callback — rewrite the model's tool-call arguments with
    whatever the deterministic pipeline already resolved this turn, field by
    field, for every backend (Gemini, Sarvam, Llama).

    This runs on the model's LlmResponse *before* the function_call event is
    emitted, so corrections flow to BOTH the recorded tool call (what
    api.py/main.py, tracing, and the eval read off the event) and the tool
    itself. A before_tool_callback is too late here: by then the function_call
    event has already been emitted with the model's raw args, so the correction
    would drive tool execution but stay invisible to everything reading the
    event (verified: the mutation fired but the recorded args were unchanged).

    Four independent enforcement passes, each scoped to only the tools/fields
    where it's meaningful:

    1. Dates (_PIPELINE_DATE_AUTHORITATIVE_TOOLS / _PIPELINE_DATE_FIELDS) —
       the original mechanism, unchanged. Also covers enrich_transactions'
       `clauses` array (KI-2 multi-merchant per-clause date scoping): each
       clause's start_date/end_date is overridden with the pipeline's
       matching resolved clause (see _override_clause_fields), and any
       top-level start_date/end_date riding alongside a non-empty `clauses`
       list is wiped to None (build_query() ignores flat dates whenever
       `clauses` is present, so a top-level date there is dead at best and,
       if ever read by something other than build_query, actively
       misleading — confirmed live on Qwen).
    2. Non-date fields (_PIPELINE_FIELD_AUTHORITATIVE_TOOLS) — merchant/
       merchants/category/transaction_type/min_amount/max_amount on
       enrich_transactions, merchant on decline_summary_tool. Overrides a
       field only when the pipeline actually resolved it (non-null); a field
       the pipeline left unresolved is left to the model.
    3. Merchant hallucination guard (_MERCHANT_VALIDATION_TOOLS) — when the
       pipeline resolved NO merchant this turn, the model's own merchant
       guess is validated against KNOWN_MERCHANTS (via resolve_merchant());
       an unresolvable value is cleared rather than sent to SQL as a
       silently-zero-matching filter. This is what actually fixes "show my
       dining transactions": pass 2 forces category=["Food & Dining"], but
       only this pass clears a hallucinated merchant="Dining" riding
       alongside it, since the pipeline never resolved a merchant value of
       its own to force in its place.
    4. Dispute merchant authority (_DISPUTE_MERCHANT_TOOL) — the pipeline's
       canonical (city-stripped) merchant name overrides get_auth_trans_
       details' merchant arg whenever the pipeline resolved one, fixing a
       known failure where a raw "AMAZON INDIA BANGALORE" description fails
       that tool's LIKE match against merchant_details.merchant_name
       ("Amazon India").
    5. Transaction-type synonym normalization (_TRANSACTION_TYPE_SYNONYMS) —
       when the pipeline resolved no transaction_type this turn, a "debit"/
       "credit" synonym from the model is normalized to "Dr"/"Cr" (or
       cleared if it's neither), since enrich_transactions rejects anything
       outside that enum outright.
    """
    pipeline_result = callback_context.state.get("pipeline_result")
    # A "ready" pipeline_result normally means the pipeline resolved intent/
    # filters and is handing off to the model specifically to pick a tool and
    # call it — every ready turn EXCEPT dispute_step==3 (the one turn that is
    # deliberately model-formatted free text by design, see
    # _handle_dispute_confirmation in pipeline.py; routing_guidance there says
    # "Do NOT call any tool"). Only the tool-expecting turns get the safety
    # net below.
    expects_tool_call = bool(
        pipeline_result
        and pipeline_result.get("status") == "ready"
        and not pipeline_result.get("dispute_step")
    )

    if not llm_response or not llm_response.content or not llm_response.content.parts:
        # Empty/malformed response on a turn that needed a tool call -- the
        # customer would otherwise see nothing (or whatever ADK does with a
        # null response). Same fallback as the "model talked instead of
        # calling the tool" case below. llm_response itself must exist to
        # mutate (nothing to hand back to ADK otherwise).
        if expects_tool_call and llm_response is not None:
            log.warning(
                "pipeline tool-call safety net: model returned no content "
                "at all on a turn expecting a tool call; substituting a "
                "generic apology instead of an empty/raw response."
            )
            return _tool_call_safety_net(llm_response)
        return None
    if not pipeline_result or pipeline_result.get("status") != "ready":
        return None
    filters = pipeline_result.get("filters") or {}
    resolved_dates = {f: filters.get(f) for f in _PIPELINE_DATE_FIELDS
                       if filters.get(f) is not None}
    pipeline_clauses = filters.get("clauses") or []
    dispute_merchant = filters.get("merchant") or (
        (pipeline_result.get("selected_transaction") or {}).get("merchant")
    )

    changed = False
    has_function_call = False
    for part in llm_response.content.parts:
        fc = getattr(part, "function_call", None)
        if not fc or not fc.name:
            continue
        has_function_call = True
        args = dict(fc.args or {})
        tool_changed = False

        # Pass 1: dates + clauses.
        if fc.name in _PIPELINE_DATE_AUTHORITATIVE_TOOLS:
            if pipeline_clauses:
                # The pipeline resolved a genuine multi-clause split (KI-2)
                # this turn. Do not trust the model's clauses/flat-field
                # output at all — force the pipeline's clauses array
                # wholesale and clear every flat field that could conflict
                # with it. Confirmed live (Qwen): a resolved multi-clause
                # split can be silently discarded in favor of a flat,
                # incorrectly-merged query instead of even attempting a
                # clauses-shaped response, so per-field merging into
                # whatever the model returned is not sufficient here.
                if args.get("clauses") != pipeline_clauses:
                    log.info("pipeline clause authority: forcing full "
                             "clauses array (model did not use clauses, or "
                             "diverged from resolved split)")
                    args["clauses"] = pipeline_clauses
                    tool_changed = True
                for field in ("merchant", "merchants", "start_date", "end_date",
                              "min_amount", "max_amount"):
                    if args.get(field) is not None:
                        args[field] = None
                        tool_changed = True
            else:
                for field, value in resolved_dates.items():
                    if args.get(field) != value:
                        log.info("pipeline date authority: %s %r -> %r",
                                 field, args.get(field), value)
                        args[field] = value
                        tool_changed = True

                # The pipeline resolved no clauses this turn, so the
                # wholesale-force branch above never runs -- and `clauses`
                # isn't in _PIPELINE_FIELD_AUTHORITATIVE_TOOLS (Pass 2)
                # either. That leaves a `clauses` array the MODEL invented
                # entirely on its own (for a multi-merchant query the
                # extraction layer failed to split) completely unvalidated.
                # Confirmed live 2026-08-04: this is a second, independent
                # place the same "correct month/day, wrong year" hallucination
                # can reach the DB, on a call this callback never otherwise
                # touches (see DECISIONS.md). No original query text is
                # available at this callback to apply the "last year"/
                # explicit-year exemption the extraction-layer gate uses, so
                # this is deliberately the more conservative variant: any
                # clause date landing in a year before today's (outside the
                # Jan-Mar boundary-crossing exemption) is cleared rather than
                # risked.
                model_clauses = args.get("clauses")
                if isinstance(model_clauses, list) and model_clauses:
                    today = date.today()
                    for clause in model_clauses:
                        if not isinstance(clause, dict):
                            continue
                        for field in ("start_date", "end_date"):
                            if date_looks_hallucinated(clause.get(field), today, ""):
                                log.warning(
                                    "pipeline clause date guard: clearing "
                                    "implausible %s=%r on an unresolved-clause "
                                    "tool call (merchant=%r)",
                                    field, clause.get(field), clause.get("merchant"),
                                )
                                clause[field] = None
                                tool_changed = True

        # Pass 2: every other pipeline-resolved field this tool accepts.
        for field in _PIPELINE_FIELD_AUTHORITATIVE_TOOLS.get(fc.name, ()):
            value = filters.get(field)
            if value is None:
                continue
            if args.get(field) != value:
                log.info("pipeline field authority: %s.%s %r -> %r",
                         fc.name, field, args.get(field), value)
                args[field] = value
                tool_changed = True

        # Pass 3: hallucinated-merchant guard when the pipeline resolved none.
        if fc.name in _MERCHANT_VALIDATION_TOOLS and filters.get("merchant") is None:
            raw = args.get("merchant")
            if isinstance(raw, str) and raw.strip():
                canonical = resolve_merchant(raw.strip())
                if canonical not in KNOWN_MERCHANTS:
                    log.info("pipeline merchant authority: clearing hallucinated "
                              "merchant %r on %s (not a known merchant, pipeline "
                              "resolved none this turn)", raw, fc.name)
                    args["merchant"] = None
                    tool_changed = True

        # Pass 4: dispute-turn canonical merchant.
        if fc.name == _DISPUTE_MERCHANT_TOOL and dispute_merchant:
            if args.get("merchant") != dispute_merchant:
                log.info("pipeline dispute-merchant authority: %r -> %r",
                         args.get("merchant"), dispute_merchant)
                args["merchant"] = dispute_merchant
                tool_changed = True

        # Pass 5: transaction_type synonym normalization when unresolved.
        if fc.name == "enrich_transactions" and filters.get("transaction_type") is None:
            raw = args.get("transaction_type")
            if isinstance(raw, str) and raw.strip():
                normalized = _TRANSACTION_TYPE_SYNONYMS.get(raw.strip().lower(), raw.strip())
                if normalized not in _VALID_TRANSACTION_TYPES:
                    normalized = None
                if args.get("transaction_type") != normalized:
                    log.info("pipeline transaction_type authority: %r -> %r",
                             args.get("transaction_type"), normalized)
                    args["transaction_type"] = normalized
                    tool_changed = True

        if tool_changed:
            fc.args = args
            changed = True

    if expects_tool_call and not has_function_call:
        # This is the exact gap the qwen_augmentation.txt leak exploited: a
        # turn where the pipeline resolved everything and handed off to the
        # model specifically to pick+call a tool, but the model emitted pure
        # prose instead (reciting its own instructions, or anything else).
        # response_formatter_callback's deterministic templating is an
        # after_tool_callback -- it only ever runs when a tool actually
        # executed, so a no-tool-call turn used to reach the customer as
        # whatever raw text the model produced, completely unchecked. Since
        # we can't tell a bad no-tool-call response apart from a good one
        # without re-invoking the model (double the latency/cost for a rare
        # case), substitute a safe generic reply rather than risk another
        # confused turn or arbitrary model prose reaching the customer.
        log.warning(
            "pipeline tool-call safety net: model returned text with no "
            "function_call on a turn expecting one (intent=%s); "
            "substituting a generic apology instead of raw model text.",
            pipeline_result.get("detected_intent"),
        )
        return _tool_call_safety_net(llm_response)

    return llm_response if changed else None


def _tool_call_safety_net(llm_response):
    """Replaces a model response with a safe, generic reply. Used only when
    a turn expected a tool call and didn't get one -- see the callers above.
    Preserves every other LlmResponse field (partial, turn_complete, etc.),
    only swapping content, so ADK's flow treats it exactly like any other
    plain-text final response."""
    llm_response.content = types.Content(
        role="model", parts=[types.Part(text=GENERIC_APOLOGY_MESSAGE)]
    )
    return llm_response


def response_formatter_callback(tool, args, tool_context, tool_response):
    """after_tool_callback — deterministic reply rendering for tools that
    statically declare `formatter = "template"`.

    Reads the declared formatter spec off the underlying tool function (a
    STATIC per-tool property, never decided per request). For a "template"
    tool it runs the tool's format_response(), attaches the rendered string as
    `display_response`, and sets skip_summarization=True so ADK's flow loop
    treats the function-response event as final and makes NO second model
    call (see is_final_response() in google.adk.events.event). The app layer
    (api.py / main.py) renders `display_response`.

    A tool that declares "model" (or declares nothing) is left untouched, so
    the second formatting model call proceeds exactly as before. If the
    formatter returns None (unknown output shape), we also fall back to the
    model rather than emit an empty reply.
    """
    func = getattr(tool, "func", None)
    if getattr(func, "formatter", "model") != "template":
        return None

    formatter_fn = getattr(func, "format_response", None)
    if formatter_fn is None or not isinstance(tool_response, dict):
        return None

    try:
        display = formatter_fn(tool_response, tool_context)
    except Exception:
        log.exception("Formatter for tool %s failed; falling back to model", tool.name)
        return None

    if not display:
        return None

    tool_context.actions.skip_summarization = True
    new_response = dict(tool_response)
    new_response["display_response"] = display
    return new_response


# --- LLM backend selection (config-level only; trivially reversible) ---------
# One switch, three values: MODEL_BACKEND=sarvam | gemini | qwen. Nothing
# else in the turn -- tools, formatter registry, after_tool_callback,
# prompts -- changes based on this. gemini is the default (free-tier API
# key, simplest quickstart). See README.md for what each backend needs.
MODEL_BACKEND = os.getenv("MODEL_BACKEND", "gemini")  # "gemini" | "sarvam" | "qwen"

if MODEL_BACKEND == "qwen":
    # See agents/backends/qwen_llm.py's module docstring for the load-bearing
    # serving/format/normalization decisions this backend makes. QWEN_MODE
    # (env: local | remote) picks in-process vs. remote-HTTP serving inside
    # that adapter -- this call site doesn't need to know which.
    _model = QwenLlm()
    _generate_content_config = None
elif MODEL_BACKEND == "sarvam":
    # Route Sarvam through the custom BaseLlm adapter, NOT plain LiteLlm. This is
    # deliberate and load-bearing for injection safety: the adapter's
    # _response_to_llm_response reads ONLY message.content + tool_calls and
    # discards Sarvam's reasoning payload, whereas LiteLlm's OpenAI-compatible
    # path converts provider reasoning into visible "thought" text parts. Those
    # reasoning tokens name tools/schema ("Use enrich_transactions with ..."),
    # which surfaces as a customer-facing leak: routing the identical config
    # (reasoning_effort=low) through LiteLlm dropped the injection holdout from
    # 5/5 to 1/5 on this eval. The adapter also pins reasoning_effort to the
    # lowest setting. thinking_config is Gemini-specific and unused here.
    _model = SarvamLlm(model=os.getenv("SARVAM_MODEL", "sarvam-105b"))
    _generate_content_config = None
else:
    _model = Gemini(
        model="gemini-flash-latest",
        retry_options=types.HttpRetryOptions(
            attempts=6,
            initial_delay=1.0,
            max_delay=20.0,
            exp_base=2.0,
        ),
    )
    _generate_content_config = None

# Qwen-only prompt augmentation (Phase 2): extra tool-call-discipline rules
# (date fidelity, negation/exclusion, minimalism, type fidelity) that the
# small local Qwen model (MODEL_BACKEND="llama", see LLAMA_MODEL) needs
# spelled out with worked examples. Lives entirely in its own file
# (prompts/qwen_augmentation.txt) so it never touches base_prompt.txt or any
def get_instruction(tool_context) -> str:
    """Wraps agents.pipeline.get_dynamic_instruction for sarvam/gemini.
    Both return get_dynamic_instruction()'s result unmodified.

    MODEL_BACKEND == "qwen" is a fully separate composition path (its own
    dedicated prompts/qwen/ prompt set, not get_dynamic_instruction's
    base_prompt.txt) -- see agents/qwen_prompt.py. The per-turn module trace
    it returns is logged (Step 4 of the task brief: "log which modules got
    included on every real call", used to correlate a specific failure with
    which modules fired that turn) -- NOT written to tool_context.state:
    this callback receives a ReadonlyContext here (its .state is a
    mappingproxy), unlike the mutable ToolContext callbacks elsewhere in
    this file, so state mutation isn't available at this call site.
    """
    if MODEL_BACKEND == "qwen":
        prompt, trace = get_qwen_instruction(tool_context)
        log.info("qwen_prompt_trace: %s", trace)
        # Set for THIS turn's request-scoped ContextVar, read by
        # qwen_llm.py's generate_content_async -- the only correct source
        # of truth for "is this turn confirmation-only", per Decision 6 in
        # qwen_llm.py (replaces a string-match check that had a live
        # false-positive incident: base_prompt.txt's own text contains the
        # substring that check looked for, on every turn).
        _qwen_confirmation_only_turn.set(trace["confirmation_only_module"])
        # Decision 7 (qwen_llm.py): the deterministic yes/no/unclear reply,
        # already fully resolved by get_qwen_instruction via keyword
        # matching -- when set, generate_content_async returns this directly
        # and skips the remote Qwen call for this turn entirely.
        _qwen_deterministic_confirmation_reply.set(
            trace.get("deterministic_confirmation_reply")
        )
        return prompt

    return get_dynamic_instruction(tool_context)


root_agent = Agent(
    name="transaction_agent",
    model=_model,
    description="HDFC Bank Credit Card Transaction Agent",

    instruction=get_instruction,
    generate_content_config=_generate_content_config,
    tools=[
        enrich_transactions,        # inquire intent
        decline_summary_tool,       # decline intent
        get_auth_trans_details,     # dispute intent
    ],
    # Deterministic tool-call correction: every field the pipeline resolved
    # this turn (dates, merchant, category, transaction_type, amounts) wins
    # over the model's own arguments for that field. Applied on the model
    # response so the corrected call is what gets recorded and executed. See
    # callback above.
    after_model_callback=pipeline_authority_callback,
    # Deterministic Python rendering of tool output -> reply, which sets
    # skip_summarization for "template" tools and eliminates the second
    # (formatting) model call. See response_formatter_callback above.
    after_tool_callback=response_formatter_callback,
)
