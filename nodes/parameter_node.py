import logging

from extractors.parameter_extractor import (
    extract_parameters,
    extract_missing_parameters,
    get_active_backend,
    normalize_response,
    validate_response,
)
from extractors.fast_param_extractor import (
    run_layered_extraction_traced,
    PARTIAL_EXTRACTION_FIELDS,
    missing_or_low_confidence_fields,
)
from errors.exceptions import ToolValidationError

log = logging.getLogger(__name__)


def _partial_filters_from_merged(merged: dict, intent: str):
    """Build a TransactionFilters straight from whatever the fast path (Layer
    1/2/3) already resolved, leaving every unresolved field None -- the same
    dict-assembly + normalize_response/validate_response pipeline
    extractors/fast_param_extractor.py's own _layered() already applies on
    its non-defer path, just applied here on a genuinely PARTIAL `merged`.

    Used ONLY for MODEL_BACKEND=qwen (see the call site below): Qwen's
    architecture is a single merged extraction+tool-selection call (see
    DECISIONS.md / prompts/qwen/TODO.md), so there is no separate
    extraction-fallback model call for it the way Sarvam/Gemini/Llama each
    have one. Without this, a query the fast path only partially resolved
    would fall through extract_missing_parameters/extract_parameters's
    unconditional final branch in extractors/parameter_extractor.py's
    _generate_json_text -- which has no "qwen" case and silently calls
    GEMINI instead (confirmed live; not a hypothetical -- see this
    session's DECISIONS.md entry). That would mean Qwen's own STILL
    MISSING extraction (agents/qwen_prompt.py) never actually gets
    exercised for any query the fast path doesn't fully resolve, silently
    turning every such turn into a Gemini-extraction + Qwen-tool-selection
    hybrid instead of the intended pure-Qwen merged call.
    """
    response = {
        "start_date": merged.get("start_date"),
        "end_date": merged.get("end_date"),
        "merchant": merged.get("merchant"),
        "merchants": merged.get("merchants"),
        "category": merged.get("category"),
        "transaction_type": merged.get("transaction_type"),
        "decline_type": merged.get("decline_type") if intent == "decline" else None,
        "min_amount": merged.get("min_amount"),
        "max_amount": merged.get("max_amount"),
        "exclude_merchants": merged.get("exclude_merchants"),
        "exclude_categories": merged.get("exclude_categories"),
        "clauses": merged.get("clauses"),
        "sort_by": merged.get("sort_by", "transaction_date"),
        "sort_order": merged.get("sort_order", "DESC"),
        "limit": merged.get("limit"),
    }
    return validate_response(normalize_response(response))


def parameter_node(
    query: str,
    intent: str,
    trace: dict | None = None,
):
    """
    Extract structured parameters.

    Tries the deterministic + RAG fast path first (Layer 1 + Layer 2 in
    fast_param_extractor). It returns a TransactionFilters only when it fully
    accounted for the query; otherwise it returns None and we fall back to
    the Gemini extractor, which is the proven path and owns its own cache.

    When the fast path defers but partially resolved the query (Phase 6),
    a NARROWER Gemini call is tried first -- asking only for the fields
    that are missing or below their confidence floor, with everything else
    passed as fixed context -- before falling back to a full re-extraction.
    This only fires when at least one field was already confidently
    resolved; a query the fast path made zero progress on goes straight to
    the full extractor exactly as before (a narrow call would be identical
    in scope to the full one there, for extra complexity and no benefit).

    A ToolValidationError from the fast path propagates exactly as it would
    from Gemini (same normalize/validate). Any other unexpected fast-path
    failure is already caught inside the fast path, which degrades to None so
    we still reach Gemini here.

    MODEL_BACKEND=qwen is a separate case, handled before any of the above:
    it never calls a Gemini/Sarvam/Llama extraction fallback at all -- see
    _partial_filters_from_merged's docstring.

    `trace` (optional): if provided, it is populated with which extraction
    layer resolved the query — the fast-path per-field trace and whether the
    final source was "fast" or "gemini". This is observability only; passing
    it does not change what is returned (the traced fast path does the exact
    same work as the untraced one).
    """
    fast, fast_trace = run_layered_extraction_traced(query=query, intent=intent)
    if trace is not None:
        trace["fast_path"] = fast_trace
    if fast is not None:
        if trace is not None:
            trace["source"] = "fast"
        return fast

    merged = fast_trace.get("merged") or {}
    field_confidence = fast_trace.get("field_confidence") or {}
    missing = missing_or_low_confidence_fields(merged, field_confidence, intent)

    if get_active_backend() == "qwen":
        # Qwen's architecture is a single merged extraction+tool-selection
        # call (agents/backends/qwen_llm.py, agents/qwen_prompt.py) -- there
        # is no separate extraction-fallback model call for it the way
        # sarvam/gemini/llama each have one below. Without this branch,
        # extract_missing_parameters/extract_parameters's _generate_json_text
        # has no "qwen" case and falls through to its unconditional final
        # branch, which silently calls GEMINI instead (confirmed live this
        # session -- see DECISIONS.md). See _partial_filters_from_merged's
        # docstring for the full reasoning.
        if trace is not None:
            trace["source"] = "qwen_still_missing"
        return _partial_filters_from_merged(merged, intent)

    if missing and len(missing) < len(PARTIAL_EXTRACTION_FIELDS):
        try:
            filters, partial_prompt = extract_missing_parameters(
                query=query, intent=intent,
                already_resolved=merged, missing_fields=missing,
            )
        except ToolValidationError:
            # Genuinely invalid data (e.g. a bad date) -- propagate exactly
            # as the full extraction path would, don't mask it with a retry.
            raise
        except (ValueError, RuntimeError) as error:
            # The expected, documented failure shape from extract_missing_
            # parameters' own 2-attempt retry loop (bad/truncated JSON from
            # the model, or a transient network error) -- a known,
            # already-tracked reliability gap (see DECISIONS.md), not a
            # surprise. One concise line, not a full traceback, so a
            # genuinely novel failure below doesn't get lost in noise.
            log.warning(
                "partial %s extraction failed (%s: %s); falling back to "
                "full extraction",
                get_active_backend(), error.__class__.__name__, str(error)[:150],
            )
        except Exception:
            # Anything else here is genuinely unexpected -- keep the full
            # traceback.
            log.exception(
                "partial extraction failed with an unexpected error type; "
                "falling back to full extraction"
            )
        else:
            if trace is not None:
                trace["source"] = f"{get_active_backend()}_partial"
                trace["partial_missing_fields"] = missing
                trace["partial_prompt"] = partial_prompt
            return filters

    if trace is not None:
        trace["source"] = get_active_backend()
    return extract_parameters(
        query=query,
        intent=intent,
    )
