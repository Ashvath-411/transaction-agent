"""
Unit-level, no-GPU-no-network regression tests for the 3 confirmed Qwen
adapter bugs fixed in this pass (see DECISIONS.md for the incidents):

  1. Confirmation-only turns still emitting a tool call.
  2. Native <tool_call>{"name", "arguments"} format instead of the
     trained bare {"tool", "args"} JSON.
  3. max_new_tokens=300 truncating multi-merchant/multi-clause calls.

Same pattern as the eos_token_id fix's verification: exercise the parsing/
composition logic directly with mocked/synthetic model output, no live
model call, no GPU, no network.
"""
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.qwen_prompt import (
    CONFIRMATION_ONLY_MARKER,
    classify_confirmation_reply,
    compose_confirmation_reply,
    compose_qwen_prompt,
    get_qwen_instruction,
)
from agents.backends.qwen_llm import (
    QwenLlm,
    _extract_first_json_object,
    _normalize_tool_call_obj,
    confirmation_only_turn,
    deterministic_confirmation_reply,
)


def _qwen() -> QwenLlm:
    return QwenLlm()


# ── Bug 1: confirmation-only turns ───────────────────────────────────────

def test_confirmation_only_module_present_in_composed_prompt():
    prompt, trace = compose_qwen_prompt(
        intent="dispute", query="yeah", filters={},
        detected_intent="dispute", confidence_tier="EXECUTE",
        is_confirmation_only=True,
    )
    assert trace["confirmation_only_module"] is True
    assert CONFIRMATION_ONLY_MARKER in prompt


def test_confirmation_only_marker_also_appears_on_normal_turns():
    """Root-cause regression test for the live false-positive incident:
    base_prompt.txt's own RULE 0 text legitimately contains the
    CONFIRMATION_ONLY_MARKER substring on EVERY turn, confirmation-only or
    not -- this is exactly why detection must never be a substring check
    against composed prompt text (see qwen_llm.py's Decision 6)."""
    prompt, trace = compose_qwen_prompt(
        intent="inquire", query="show my recent transactions", filters={},
        detected_intent="inquire", confidence_tier="DIRECT",
        is_confirmation_only=False,
    )
    assert trace["confirmation_only_module"] is False
    assert CONFIRMATION_ONLY_MARKER in prompt, (
        "if this ever becomes False, the root-cause premise changed -- "
        "re-check whether contextvar-based detection is still necessary"
    )


def test_confirmation_only_detection_is_a_contextvar_not_prompt_text():
    """The actual fix: qwen_llm.py's generate_content_async must derive
    is_confirmation_only from the request-scoped ContextVar (set by
    agents/agent.py's get_instruction from compose_qwen_prompt's own
    trustworthy trace), never by inspecting prompt text."""
    from agents.backends.qwen_llm import confirmation_only_turn

    assert confirmation_only_turn.get() is False  # safe default when unset
    token = confirmation_only_turn.set(True)
    try:
        assert confirmation_only_turn.get() is True
    finally:
        confirmation_only_turn.reset(token)
    assert confirmation_only_turn.get() is False  # cleanly reset


def test_agent_module_sets_the_same_contextvar_qwen_llm_reads():
    """Guards against agent.py and qwen_llm.py ending up with two separate
    ContextVar instances (e.g. from a copy/reimport mistake) -- would
    silently reintroduce this exact class of bug."""
    import agents.agent as agent_module
    from agents.backends.qwen_llm import confirmation_only_turn

    assert agent_module._qwen_confirmation_only_turn is confirmation_only_turn


def test_confirmation_only_module_is_prepended_before_base_prompt():
    """Bug 1 fix #1: the module must appear BEFORE base_prompt.txt's RULE 0
    / tool-schema priming, not after it, for attention primacy."""
    prompt, _ = compose_qwen_prompt(
        intent="dispute", query="yeah", filters={},
        detected_intent="dispute", confidence_tier="EXECUTE",
        is_confirmation_only=True,
    )
    marker_pos = prompt.index(CONFIRMATION_ONLY_MARKER)
    rule0_pos = prompt.index("RULE 0 — EVERY TURN YOU RECEIVE ENDS IN EXACTLY ONE TOOL CALL")
    assert marker_pos < rule0_pos, "confirmation-only override must precede base_prompt's RULE 0"


def test_confirmation_only_turn_with_toolcall_shaped_output_is_rejected():
    """Bug 1 fix #3 (safety net): even a well-formed {"tool", "args"}
    response must be treated as a failure on a confirmation-only turn, not
    silently accepted as a real tool call."""
    q = _qwen()
    raw = '{"tool": "get_auth_trans_details", "args": {"merchant": "Amazon India"}}'
    resp = q._raw_text_to_llm_response(raw, is_confirmation_only=True)
    assert resp.error_code == "QWEN_CONFIRMATION_TURN_TOOL_CALL"
    assert resp.content is None


def test_confirmation_only_turn_with_plain_text_is_accepted():
    """Sanity check the fix doesn't break the actually-correct case."""
    q = _qwen()
    resp = q._raw_text_to_llm_response("Got it, that's resolved then.", is_confirmation_only=True)
    assert resp.error_code is None
    assert resp.content.parts[0].text == "Got it, that's resolved then."


def test_same_toolcall_output_is_accepted_when_not_confirmation_only():
    """Same raw output as the rejection test above, but on a normal turn
    -- must still work as a real tool call (regression guard against the
    fix being too broad)."""
    q = _qwen()
    raw = '{"tool": "get_auth_trans_details", "args": {"merchant": "Amazon India"}}'
    resp = q._raw_text_to_llm_response(raw, is_confirmation_only=False)
    assert resp.error_code is None
    fc = resp.content.parts[0].function_call
    assert fc.name == "get_auth_trans_details"
    assert fc.args == {"merchant": "Amazon India"}


# ── Bug 2: native <tool_call>{"name", "arguments"} recovery ─────────────

def test_native_tool_call_tags_with_string_encoded_arguments_recovered():
    """The exact captured live failure: <tool_call> wrapper, native
    name/arguments keys, arguments as a JSON-encoded STRING not a nested
    object. Must now recover into a real tool call, not be rejected."""
    raw = (
        '<tool_call>\n{"name": "enrich_transactions", '
        '"arguments": "{\\"merchant\\": \\"Swiggy\\", \\"min_amount\\": 2000.0}"}\n</tool_call>'
    )
    q = _qwen()
    resp = q._raw_text_to_llm_response(raw, is_confirmation_only=False)
    assert resp.error_code is None, f"expected recovery, got error: {resp.error_code} / {resp.error_message}"
    fc = resp.content.parts[0].function_call
    assert fc.name == "enrich_transactions"
    assert fc.args == {"merchant": "Swiggy", "min_amount": 2000.0}


def test_native_tool_call_tags_with_nested_object_arguments_recovered():
    """Same native shape, but arguments already a nested object (not a
    string) -- the other half of the {name, arguments} recovery path."""
    raw = '<tool_call>{"name": "enrich_transactions", "arguments": {"merchant": "Zomato"}}</tool_call>'
    q = _qwen()
    resp = q._raw_text_to_llm_response(raw, is_confirmation_only=False)
    assert resp.error_code is None
    fc = resp.content.parts[0].function_call
    assert fc.name == "enrich_transactions"
    assert fc.args == {"merchant": "Zomato"}


def test_genuinely_malformed_json_still_rejected_not_silently_passed_through():
    """Decision 4's original leak fix must still hold: neither shape
    matching is still a failure, not text passed to the customer."""
    q = _qwen()
    raw = '{"foo": "bar"}'
    resp = q._raw_text_to_llm_response(raw, is_confirmation_only=False)
    assert resp.error_code == "QWEN_MALFORMED_TOOL_CALL"
    assert resp.content is None


def test_extract_first_json_object_strips_tool_call_tags():
    raw = '<tool_call>\n{"a": 1}\n</tool_call>'
    assert _extract_first_json_object(raw) == {"a": 1}


def test_normalize_tool_call_obj_prefers_trained_shape():
    obj = {"tool": "x", "args": {"a": 1}}
    assert _normalize_tool_call_obj(obj) == ("x", {"a": 1})


def test_normalize_tool_call_obj_rejects_unrecognized_shape():
    assert _normalize_tool_call_obj({"foo": "bar"}) == (None, None)


def test_normalize_tool_call_obj_rejects_unparseable_arguments_string():
    obj = {"name": "x", "arguments": "not valid json"}
    assert _normalize_tool_call_obj(obj) == (None, None)


# ── Bug 3: max_new_tokens raised to 500 ──────────────────────────────────

def test_local_adapter_max_new_tokens_is_500():
    assert QwenLlm().max_new_tokens == 500


def test_remote_server_default_max_new_tokens_is_500():
    """Static, no-network check of remote/qwen_server.py's request schema
    default. Safe to import: model loading only happens in an
    @app.on_event("startup") handler, never at import time."""
    os.environ.setdefault("QWEN_API_KEY", "test-key-not-a-secret")
    sys.path.insert(0, str(ROOT / "remote"))
    import qwen_server  # noqa: E402

    assert qwen_server.GenerateRequest.model_fields["max_new_tokens"].default == 500


# ── Decision 7: confirmation-only turns skip the model entirely ──────────
# Qwen failed this exact turn type 5 times in a row across multiple prompt
# variants and output formats even with Bug 1's fixes (above) in place.
# These tests cover the deterministic keyword-matching replacement -- no
# model call, no GPU, no network, same as every other test in this file.

def test_classify_confirmation_reply_confirm_words():
    for text in ("yes", "Yeah", "yep!", "sure", "correct", "right", "yes that's me"):
        assert classify_confirmation_reply(text) == "confirm", text


def test_classify_confirmation_reply_deny_words():
    for text in ("no", "Nah", "nope", "wrong charge", "that's not me", "NOT ME"):
        assert classify_confirmation_reply(text) == "deny", text


def test_classify_confirmation_reply_unclear_on_anything_else():
    for text in ("", "idk", "maybe?", "what do you mean", "can you check again"):
        assert classify_confirmation_reply(text) == "unclear", text


def test_classify_confirmation_reply_unclear_when_both_signals_present():
    """Mixed/ambiguous reply must not silently pick a side."""
    assert classify_confirmation_reply("yes wait no actually") == "unclear"


def test_classify_confirmation_reply_word_boundary_not_substring():
    """'correction' contains 'correct' as a substring but is not the word
    'correct' -- must not false-positive as a confirm."""
    assert classify_confirmation_reply("I need a correction on the amount") == "unclear"


def test_classify_confirmation_reply_negated_confirm_word_is_unclear():
    """Live-caught bug: 'sure' is a confirm word, but 'not sure' means
    uncertainty, not agreement -- must be 'unclear', not 'confirm' (and not
    silently flipped to 'deny' either -- the customer didn't deny anything)."""
    for text in ("hmm not sure let me think", "not sure", "actually not right"):
        assert classify_confirmation_reply(text) == "unclear", text


def test_classify_confirmation_reply_negation_contraction_form():
    assert classify_confirmation_reply("that wasn't right") == "unclear"


def test_compose_confirmation_reply_deny_includes_dispute_url_and_no_confirm_language():
    text = compose_confirmation_reply(
        "deny",
        {
            "merchant": "Swiggy", "dispute_url": "https://example.com/dispute",
            "selected_transaction": {"amount": 1076.49, "transaction_date": "2026-08-05"},
        },
    )
    assert "https://example.com/dispute" in text
    assert "swiggy" in text.lower()
    assert "1,076.49" in text


def test_compose_confirmation_reply_confirm_omits_dispute_url():
    text = compose_confirmation_reply(
        "confirm",
        {"merchant": "Swiggy", "dispute_url": "https://example.com/dispute", "selected_transaction": {}},
    )
    assert "https://example.com/dispute" not in text
    assert "swiggy" in text.lower()


def test_compose_confirmation_reply_unclear_is_direct_reask():
    text = compose_confirmation_reply("unclear", {})
    assert text == "Just to confirm — do you recognize this transaction? Please answer yes or no."


def test_compose_confirmation_reply_handles_missing_transaction_details():
    """selected_transaction absent (dispute opened without ever resolving a
    specific record) must not crash -- falls back to a merchant-only phrase."""
    text = compose_confirmation_reply("confirm", {"merchant": "Amazon India"})
    assert "amazon india" in text.lower()


class _FakeState(dict):
    pass


class _FakeCtx:
    def __init__(self, state: dict):
        self.state = state


def test_get_qwen_instruction_resolves_deterministic_reply_for_confirmation_turn():
    pipeline_result = {
        "status": "ready", "detected_intent": "dispute", "dispute_step": 3,
        "customer_reply": "no that's not me",
        "dispute_context": {
            "merchant": "Amazon India", "dispute_url": "https://example.com/dispute",
            "selected_transaction": {"amount": 999.0, "transaction_date": "2026-08-01"},
        },
    }
    _, trace = get_qwen_instruction(_FakeCtx({"pipeline_result": pipeline_result}))
    assert trace["confirmation_only_module"] is True
    assert trace["confirmation_reply_classification"] == "deny"
    assert "https://example.com/dispute" in trace["deterministic_confirmation_reply"]


def test_get_qwen_instruction_leaves_deterministic_reply_none_on_normal_turn():
    pipeline_result = {
        "status": "ready", "detected_intent": "inquire", "filters": {},
        "intent_tier": "DIRECT",
    }
    _, trace = get_qwen_instruction(
        _FakeCtx({"pipeline_result": pipeline_result, "last_query_text": "show my transactions"})
    )
    assert trace["confirmation_only_module"] is False
    assert trace["deterministic_confirmation_reply"] is None


def test_agent_module_sets_the_same_deterministic_reply_contextvar_qwen_llm_reads():
    """Same identity guard as the confirmation_only_turn ContextVar test
    above, for the new Decision 7 ContextVar."""
    import agents.agent as agent_module

    assert agent_module._qwen_deterministic_confirmation_reply is deterministic_confirmation_reply


def _run(coro_factory):
    """Drive an async generator to completion, collecting yielded values."""
    async def _collect():
        results = []
        async for item in coro_factory():
            results.append(item)
        return results
    return asyncio.run(_collect())


class _FakeReqConfig:
    system_instruction = "irrelevant for this test"
    tools = None


class _FakeReq:
    contents: list = []
    config = _FakeReqConfig()


def test_confirmation_only_turn_with_deterministic_reply_never_calls_remote():
    """The core Decision 7 behavior: when both ContextVars are set, the
    remote Qwen server is never invoked -- a genuine zero-model-call turn,
    not just a smaller/faster one."""
    from agents.backends import qwen_llm as qwen_llm_module

    token_a = confirmation_only_turn.set(True)
    token_b = deterministic_confirmation_reply.set("Since you don't recognise it, here's the link.")

    called = {"n": 0}
    orig_generate = qwen_llm_module._QwenRemoteClient.generate

    async def _spy(*args, **kwargs):
        called["n"] += 1
        return await orig_generate(*args, **kwargs)

    qwen_llm_module._QwenRemoteClient.generate = classmethod(_spy)
    try:
        model = _qwen()
        results = _run(lambda: model.generate_content_async(_FakeReq()))
    finally:
        qwen_llm_module._QwenRemoteClient.generate = orig_generate
        confirmation_only_turn.reset(token_a)
        deterministic_confirmation_reply.reset(token_b)

    assert called["n"] == 0, "remote Qwen server must not be called on this turn"
    assert len(results) == 1
    assert results[0].error_code is None
    assert results[0].content.parts[0].text == "Since you don't recognise it, here's the link."


def test_normal_turn_still_calls_remote_when_deterministic_reply_unset():
    """Regression guard: the short circuit must not fire for ordinary turns
    -- confirmation_only_turn False (the default) must still reach the
    remote-call path."""
    from agents.backends import qwen_llm as qwen_llm_module

    assert confirmation_only_turn.get() is False
    assert deterministic_confirmation_reply.get() is None

    called = {"n": 0}
    orig_generate = qwen_llm_module._QwenRemoteClient.generate

    async def _spy(*args, **kwargs):
        called["n"] += 1
        return '{"tool": "enrich_transactions", "args": {}}'

    qwen_llm_module._QwenRemoteClient.generate = classmethod(_spy)
    try:
        model = _qwen()
        _run(lambda: model.generate_content_async(_FakeReq()))
    finally:
        qwen_llm_module._QwenRemoteClient.generate = orig_generate

    assert called["n"] == 1, "ordinary turns must still reach the remote Qwen server"
