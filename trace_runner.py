"""
trace_runner.py
---------------
Runs ONE query through the REAL agent pipeline and returns a complete,
structured trace of every stage — cache status, RAG intent scoring, parameter
extraction, tool-selection prompt/tokens, response formatting, per-stage
latency, and turn totals.

This is instrumentation only: it imports and drives the real modules
(agents.pipeline, agents.agent, rag.*, extractors.*, cache.redis_cache) exactly
as a live turn would. It does not reimplement any logic — where it needs a
number the app already computes (fast-path layer trace, pipeline detail_mode,
token usage), it reads the real value.

Entry point: `asyncio.run(run_trace(query))` -> dict.
"""

from __future__ import annotations

import os
import time
from typing import Any

# The pipeline already assembles a per-stage trace (intent tier/confidence/
# margin, which extraction layer resolved each field, timings) whenever this is
# set. Turn it on before importing/running anything so run_pre_pipeline emits it.
os.environ["TRACE_RESPONSE"] = "1"

from google.genai import types
from google.adk.runners import InMemoryRunner
from google.adk.utils.context_utils import Aclosing

from cache.redis_cache import (
    get_intent, get_params, get_sql, _get_client,
)
from rag import retriever
from rag.intent_classifier import (
    aggregate_scores, calculate_confidence,
    HIGH_CONFIDENCE_THRESHOLD, LOW_CONFIDENCE_THRESHOLD,
    MIN_MATCH_RRF, MIN_MATCH_TOKENS,
)
from nodes.intent_node import intent_node
from agents.pipeline import (
    run_pre_pipeline_for_session, get_dynamic_instruction,
    SHORT_CIRCUIT_STATUSES,
)

from agents.qwen_prompt import get_qwen_instruction
MODEL_BACKEND = os.getenv("MODEL_BACKEND", "sarvam").lower()
from agents.agent import root_agent
from extractors.parameter_extractor import (
    client as genai_client, build_system_prompt,
    ParameterExtractionResponse,
)

APP = "trace_app"
USER = "trace_user"
MODEL = "gemini-2.5-flash"


class _FakeCtx:
    """Minimal ToolContext stand-in exposing only `.state`, for reconstructing
    the exact system instruction get_dynamic_instruction() hands the model."""
    def __init__(self, state: dict) -> None:
        self.state = state


def _count_tokens(contents) -> int | None:
    try:
        return genai_client.models.count_tokens(
            model=MODEL,
            contents=contents,
        ).total_tokens
    except Exception:
        return None

_TOOL_SCHEMA_TEXT_CACHE: str | None = None


async def _get_tool_schema_text() -> str:
    """JSON text of the exact tool declarations ADK sends on every real call —
    built from root_agent.canonical_tools() (same resolution path the live
    agent uses), not reimplemented by hand. All 3 tools are registered
    unconditionally in agents/agent.py, so this is constant across
    turns/intents; cached once.

    NOTE on why this is a text proxy rather than a native count: the genai SDK
    flatly rejects `CountTokensConfig(tools=...)` in Gemini Developer API mode
    (`ValueError: tools parameter is only supported in Gemini Enterprise Agent
    Platform mode, not in Gemini Developer API mode`) — confirmed against this
    project's actual client (genai_client._api_client.vertexai is falsy; this
    project runs on GEMINI_API_KEY, not Vertex). There is no way to get the SDK
    to count tool-schema tokens jointly with the prompt on this API surface, so
    the closest available measurement is counting the tools' own JSON text as a
    separate `contents` call. This is an ESTIMATE of the real wire-format
    overhead, not a byte-identical count — treat it as directionally accurate,
    not exact."""
    global _TOOL_SCHEMA_TEXT_CACHE
    if _TOOL_SCHEMA_TEXT_CACHE is None:
        import json
        base_tools = await root_agent.canonical_tools()
        decls = [d for t in base_tools if (d := t._get_declaration()) is not None]
        tool_obj = types.Tool(function_declarations=decls)
        _TOOL_SCHEMA_TEXT_CACHE = json.dumps(
            tool_obj.model_dump(exclude_none=True, mode="json")
        )
    return _TOOL_SCHEMA_TEXT_CACHE


def _retrieval_breakdown(query: str) -> dict:
    """Run BM25 + dense + RRF directly (the exact functions retrieve() uses) so
    the trace can show each source's scores and the fused result."""
    retriever.initialize()
    bm25 = retriever.bm25_search(
        query, retriever.BM25_INDEX, retriever.DOCUMENTS, retriever.TOP_K_BM25
    )
    dense = retriever.dense_search(
        query, retriever.CHROMA_COLLECTION, retriever.TOP_K_DENSE
    )
    fused = retriever.reciprocal_rank_fusion(bm25, dense, retriever.TOP_K_RESULTS)
    intent_scores = aggregate_scores(fused)
    intent, confidence, margin, runner_up = calculate_confidence(fused, intent_scores)

    top_rrf = max((r["rrf_score"] for r in fused), default=0.0)
    n_tokens = len(query.split())
    if confidence >= HIGH_CONFIDENCE_THRESHOLD:
        tier = "DIRECT"
    elif confidence >= LOW_CONFIDENCE_THRESHOLD:
        tier = "LLM"
    else:
        tier = "CLARIFY"
    floor_applied = n_tokens <= MIN_MATCH_TOKENS and top_rrf < MIN_MATCH_RRF
    if floor_applied:
        tier = "CLARIFY"

    return {
        "bm25": [
            {"rank": i + 1, "intent": d["intent"], "category": d["category"],
             "score": round(d["score"], 4), "text": d["text"]}
            for i, d in enumerate(bm25)
        ],
        "dense": [
            {"rank": i + 1, "intent": d["intent"], "category": d["category"],
             "score": round(d["score"], 4), "text": d["text"]}
            for i, d in enumerate(dense)
        ],
        "fused": [
            {"rank": i + 1, "intent": d["intent"], "category": d["category"],
             "rrf_score": round(d["rrf_score"], 5), "text": d["text"]}
            for i, d in enumerate(fused)
        ],
        "intent_scores": {k: round(v, 5) for k, v in sorted(
            intent_scores.items(), key=lambda kv: kv[1], reverse=True)},
        "intent": intent,
        "confidence": round(confidence, 4),
        "margin": round(margin, 4) if margin is not None else None,
        "runner_up": runner_up,
        "top_rrf": round(top_rrf, 5),
        "tier": tier,
        "floor_applied": floor_applied,
        "thresholds": {
            "DIRECT_>=": HIGH_CONFIDENCE_THRESHOLD,
            "LLM_>=": LOW_CONFIDENCE_THRESHOLD,
            "MIN_MATCH_RRF": MIN_MATCH_RRF,
            "MIN_MATCH_TOKENS": MIN_MATCH_TOKENS,
        },
    }


def _gemini_extraction_io(query: str, intent: str) -> dict:
    """Reproduce the literal parameter-extraction Gemini call (same prompt,
    temperature, schema as extractors.parameter_extractor) so the trace can show
    the exact prompt sent and the exact JSON returned, with real token counts."""
    system_prompt = build_system_prompt(intent)
    t0 = time.perf_counter()
    resp = genai_client.models.generate_content(
        model=MODEL,
        contents=query,
        config={
            "system_instruction": system_prompt,
            "temperature": 0,
            "response_mime_type": "application/json",
            "response_schema": ParameterExtractionResponse,
        },
    )
    dt = (time.perf_counter() - t0) * 1000
    um = getattr(resp, "usage_metadata", None)
    return {
        "system_prompt": system_prompt,
        "system_prompt_lines": system_prompt.count("\n") + 1,
        "user_content": query,
        "response_text": resp.text,
        "prompt_tokens": getattr(um, "prompt_token_count", None) if um else None,
        "output_tokens": getattr(um, "candidates_token_count", None) if um else None,
        "latency_ms": round(dt, 1),
    }


async def run_trace(query: str) -> dict:
    """Drive one real turn and return the full structured trace."""
    trace: dict[str, Any] = {"query": query, "stages": {}, "timings_ms": {}}
    wall0 = time.perf_counter()

    redis_up = _get_client() is not None

    # ── STAGE 1: caches (peek pre-turn state) ─────────────────────────────────
    l1_cached = get_intent(query)

    # ── STAGE 2: RAG intent (retrieval breakdown, always computed for display) ─
    t0 = time.perf_counter()
    rag = _retrieval_breakdown(query)
    trace["timings_ms"]["intent_retrieval"] = round((time.perf_counter() - t0) * 1000, 1)

    # The real value the turn uses (cache hit -> served instantly).
    t0 = time.perf_counter()
    prediction = intent_node(query)
    trace["timings_ms"]["intent_node"] = round((time.perf_counter() - t0) * 1000, 1)
    intent = prediction["intent"]

    l2_cached = get_params(query, intent)

    trace["stages"]["cache"] = {
        "redis_up": redis_up,
        "L1_intent": {
            "hit": l1_cached is not None,
            "cached_value": (
                {"intent": l1_cached.get("intent"), "decision": l1_cached.get("decision"),
                 "confidence": round(l1_cached.get("confidence", 0), 4)}
                if l1_cached else None
            ),
            "note": ("served from cache — RAG not recomputed this turn"
                     if l1_cached else "miss — full BM25+dense+RRF ran this turn"),
        },
        "L2_params": {
            "hit": l2_cached is not None,
            "cached_value": l2_cached,
            "note": ("served from cache — extraction skipped this turn"
                     if l2_cached else "miss — extraction ran this turn"),
        },
        # L3 filled in after the tool runs (below).
        "L3_sql": None,
    }
    trace["stages"]["intent"] = {
        **rag,
        "used_prediction": {
            "intent": prediction["intent"], "decision": prediction["decision"],
            "confidence": round(prediction["confidence"], 4),
        },
        "l1_hit": l1_cached is not None,
    }

    # ── STAGE 3+4: run the REAL deterministic pipeline ────────────────────────
    runner = InMemoryRunner(agent=root_agent, app_name=APP)
    session = await runner.session_service.create_session(app_name=APP, user_id=USER)

    t0 = time.perf_counter()
    result, delta = run_pre_pipeline_for_session(query=query, session=session)
    trace["timings_ms"]["pre_pipeline"] = round((time.perf_counter() - t0) * 1000, 1)

    pipeline_trace = delta.get("pipeline_trace") or {}
    extraction = pipeline_trace.get("extraction") or {}
    fast_path = (extraction.get("fast_path") or {})
    source = extraction.get("source")

    param_stage: dict[str, Any] = {
        "source": source,  # "fast" or "gemini"
        "layer1": fast_path.get("layer1"),
        "layer2": fast_path.get("layer2"),
        "fast_decision": fast_path.get("decision"),
        "fast_reason": fast_path.get("reason"),
        "resolved_filters": extraction.get("filters"),
        "clause_split": fast_path.get("clause_split"),  # KI-2 debug (None unless attempted)
        "gemini_call": None,
    }
    if source == "gemini":
        # The pipeline already made the real extraction call; reproduce it here
        # to surface the literal prompt + response + tokens (unavailable post-hoc).
        try:
            param_stage["gemini_call"] = _gemini_extraction_io(query, intent)
        except Exception as exc:
            param_stage["gemini_call"] = {"error": f"{type(exc).__name__}: {exc}"}
        param_stage["note"] = "fast path deferred -> Gemini extraction (1 model call)"
    else:
        param_stage["note"] = "fast path fully resolved -> NO Gemini call needed"
    trace["stages"]["parameters"] = param_stage

    status = result.get("status")
    trace["stages"]["pipeline"] = {
        "status": status,
        "detected_intent": result.get("detected_intent"),
        "intent_tier": result.get("intent_tier"),
        "is_specific_query": result.get("is_specific_query"),
        "detail_mode": result.get("detail_mode"),
        "filters": result.get("filters"),
        "routing_guidance": result.get("routing_guidance"),
        "short_circuit_message": result.get("message") if status in SHORT_CIRCUIT_STATUSES else None,
    }

    # ── STAGE 5: tool-selection prompt (real composed instruction + tokens) ───
    model_calls = 0
    tokens_in = 0
    tokens_out = 0
    tool_stage: dict[str, Any] = {}
    response_stage: dict[str, Any] = {}

    if status in SHORT_CIRCUIT_STATUSES:
        tool_stage = {
            "reached_model": False,
            "note": f"status={status!r} short-circuits — the model is NEVER called this turn.",
        }
        response_stage = {
            "kind": "short_circuit",
            "reply": result.get("message"),
            "model_calls": 0,
        }
    else:
        # Reconstruct the backend-specific system instruction the model receives.
        merged_state = dict(session.state)
        merged_state.update(delta)
        ctx = _FakeCtx(merged_state)

        qwen_prompt_trace = None

        if MODEL_BACKEND == "qwen":
            instruction, qwen_prompt_trace = get_qwen_instruction(ctx)
        else:
            instruction = get_dynamic_instruction(ctx)

        system_prompt_tokens = _count_tokens(instruction)
        user_query_tokens = _count_tokens(query)

        tool_schema_text = await _get_tool_schema_text()
        tool_schema_tokens = _count_tokens(tool_schema_text)

        total_request_tokens = (
            system_prompt_tokens + user_query_tokens + tool_schema_tokens
            if (
                system_prompt_tokens is not None
                and user_query_tokens is not None
                and tool_schema_tokens is not None
            )
            else None
        )
        tool_stage = {
            "reached_model": True,
            "backend": MODEL_BACKEND,
            "composed_prompt": instruction,
            "composed_prompt_lines": instruction.count("\n") + 1,
            "qwen_prompt_trace": qwen_prompt_trace,
            # Text-only — what the caption used to (mis)represent as the whole request.
            "composed_prompt_tokens": system_prompt_tokens,
            # ESTIMATE: JSON-text token count of the 3 unconditionally-registered
            # tool declarations (see agents/agent.py root_agent.tools), counted as
            # a separate contents call. Not a native joint count — the genai SDK
            # rejects tools= in count_tokens on Gemini Developer API mode (only
            # Vertex "Enterprise Agent Platform" mode supports it), so there is no
            # way to get an exact number on this API surface. See
            # _get_tool_schema_text's docstring.
            "tool_schema_tokens": tool_schema_tokens,
            "tool_schema_tokens_is_estimate": True,
            # Sum of the two counts above — the TRUE total request size (prompt +
            # tool schemas), not just the text half.
            "total_request_tokens": total_request_tokens,
            "routing_guidance": result.get("routing_guidance"),
        }

        # Run the real model turn (tool selection + tool execution + formatting).
        msg = types.Content(role="user", parts=[types.Part(text=query)])
        # Persist the pipeline delta into the same user event, exactly like
        # run_pre_pipeline_turn does, so the model sees composed_system_prompt.
        from google.adk.events import Event, EventActions
        import uuid as _uuid
        inv = str(_uuid.uuid4())
        await runner.session_service.append_event(
            session=session,
            event=Event(invocation_id=inv, author="user", content=msg,
                        actions=EventActions(state_delta=delta) if delta else EventActions()),
        )

        tool_called = None
        tool_args = None
        display_response = None
        model_text = []
        t0 = time.perf_counter()
        async with Aclosing(
            runner.run_async(user_id=USER, session_id=session.id, new_message=msg)
        ) as agen:
            async for event in agen:
                um = getattr(event, "usage_metadata", None)
                if um is not None:
                    model_calls += 1
                    tokens_in += getattr(um, "prompt_token_count", 0) or 0
                    tokens_out += getattr(um, "candidates_token_count", 0) or 0
                for p in (event.content.parts if event.content else []):
                    fc = getattr(p, "function_call", None)
                    if fc:
                        tool_called = fc.name
                        tool_args = dict(fc.args)
                    if p.text:
                        model_text.append(p.text)
                    fr = getattr(p, "function_response", None)
                    resp = getattr(fr, "response", None) if fr else None
                    if isinstance(resp, dict) and resp.get("display_response"):
                        display_response = resp["display_response"]
        turn_ms = round((time.perf_counter() - t0) * 1000, 1)
        trace["timings_ms"]["model_turn"] = turn_ms

        tool_stage["tool_selected"] = tool_called
        tool_stage["tool_args"] = tool_args

        # Formatter mode is a STATIC per-tool property.
        formatter_mode = "model"
        tool_fn = None
        for t in root_agent.tools:
            fn = getattr(t, "func", t)
            if getattr(fn, "__name__", None) == tool_called:
                tool_fn = fn
                formatter_mode = getattr(fn, "formatter", "model")
                break

        if formatter_mode == "template":
            response_stage = {
                "kind": "template",
                "tool": tool_called,
                "formatter": "template",
                "second_model_call": False,
                "note": ("Python-rendered via after_tool_callback (skip_summarization=True) "
                         "— 0 second model call. Only 1 model call this turn (tool selection)."),
                "display_response": display_response,
                "model_calls": model_calls,
            }
        else:
            response_stage = {
                "kind": "model",
                "tool": tool_called,
                "formatter": "model",
                "second_model_call": model_calls > 1,
                "note": "Formatter=model -> a second (formatting) model call was made.",
                "display_response": display_response or "\n".join(model_text),
                "model_calls": model_calls,
            }

        # L3 SQL cache status for the selected tool + filters (peek post-run).
        try:
            if tool_called and tool_args is not None:
                l3 = get_sql(tool_called, tool_args)
                trace["stages"]["cache"]["L3_sql"] = {
                    "hit": l3 is not None,
                    "tool": tool_called,
                    "note": ("result was cached (this turn populated / reused it)"
                             if l3 is not None else "no cache entry for these exact filters"),
                }
        except Exception:
            pass

    trace["stages"]["tool_selection"] = tool_stage
    trace["stages"]["response"] = response_stage

    await runner.close()

    # ── STAGE 7: totals ───────────────────────────────────────────────────────
    # A turn can involve up to two kinds of real model call:
    #   (a) parameter extraction — ONE Gemini call, but ONLY when the fast path
    #       deferred (source == "gemini"); zero calls when it fully resolved.
    #   (b) tool selection (+ optional formatting) — the ADK Runner calls above,
    #       counted from usage_metadata events (template = 1, model-formatter = 2).
    calls: list[dict] = []
    extraction_in = extraction_out = 0
    if source == "gemini":
        gc = param_stage.get("gemini_call") or {}
        extraction_in = gc.get("prompt_tokens") or 0
        extraction_out = gc.get("output_tokens") or 0
        calls.append({
            "stage": "parameter_extraction",
            "tokens_in": extraction_in,
            "tokens_out": extraction_out,
        })
    if not (status in SHORT_CIRCUIT_STATUSES):
        calls.append({
            "stage": "tool_selection" + ("+formatting" if model_calls > 1 else ""),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "adk_llm_requests": model_calls,
        })

    total_calls = (1 if source == "gemini" else 0) + model_calls
    total_in = extraction_in + tokens_in
    total_out = extraction_out + tokens_out

    wall_ms = round((time.perf_counter() - wall0) * 1000, 1)
    trace["timings_ms"]["wall_clock_total"] = wall_ms
    trace["totals"] = {
        "model_calls": total_calls,
        "call_breakdown": calls,
        "tokens_in": total_in,
        "tokens_out": total_out,
        "tokens_total": total_in + total_out,
        "wall_clock_ms": wall_ms,
        "note": (
            "Extraction Gemini I/O shown in the trace is reproduced once to "
            "capture the literal prompt/response; its token counts (deterministic, "
            "temperature=0) are the same as the pipeline's own extraction call."
        ) if source == "gemini" else None,
    }
    return trace
