"""
Full-pipeline resolution/failure rollup (2f).

Takes every query from 2a (intent corpus), 2b (extraction corpus), 2c
(inquire e2e corpus), and the OPENING turn of every 2d/2e narrowing scenario
(multi-turn depth is already covered by those suites' own dedicated runners —
this rollup deliberately stays single-turn so every case is graded from the
same fresh-state starting condition) and drives each ONE full turn through
the REAL pipeline (agents.pipeline.run_pre_pipeline via run_pre_pipeline_turn
+ the ADK Runner against whichever MODEL_BACKEND is live — this task:
sarvam), instrumented to record:

  - resolution_stage: where this turn was ultimately resolved or failed —
    "conversational_shortcircuit" (cancel/farewell/thanks, zero calls of any
    kind), "rag_clarify" (RAG intent-tier CLARIFY, zero extraction/model
    calls), "extraction_then_clarify_no_model" (extraction ran — deterministic
    layers and/or a Sarvam fallback call — but the turn short-circuited to a
    narrow/disambiguation clarify before ever reaching tool-selection),
    "validation_gate" (ToolValidationError), "exception" (unhandled error),
    or "model_tool_selection" (reached "ready" and made the one live
    tool-selection call).
  - per-stage wall-clock timing: intent_ms, params_ms (extraction — covers
    Layer 1+2(+3) and any Sarvam fallback call inside extraction),
    model_ms (the tool-selection call, ready cases only), total_ms.
  - zero_model_call vs used_model_call, tracked SEPARATELY from resolution
    outcome — this is the number that matters for the eventual
    Sarvam-vs-merged-Qwen latency comparison (see DECISIONS.md).
  - extraction_source (fast / gemini_partial / gemini) for "ready" cases,
    read off pipeline_trace (requires TRACE_RESPONSE=1, set by this module).

This does NOT re-grade intent/filter/tool-arg correctness — that's already
2a/2b/2c's job. 2f is specifically about stage attribution, operational
pass/fail (did it resolve cleanly vs crash/validation_error), and timing
across the WHOLE corpus in one combined table, per the Part 3 report spec.

Run full report:   python -m tests.test_full_pipeline_rollup
Run quick subset:   python -m tests.test_full_pipeline_rollup --quick
Pytest (offline well-formedness only; the live run is opt-in):
  pytest tests/test_full_pipeline_rollup.py -q
"""
from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"

APP_NAME = "transaction_agent"
USER_ID = "user"


def _load_source_queries() -> list[dict]:
    """Flatten every query source into one uniform list of
    {"query": ..., "source_suite": ..., "source_id": ...} dicts."""
    out: list[dict] = []

    intent = json.loads((FIXTURES / "intent_eval_corpus.json").read_text(encoding="utf-8"))
    for c in intent["cases"]:
        out.append({"query": c["query"], "source_suite": "2a_intent", "source_id": c["id"], "quick": c.get("quick", False)})

    extraction = json.loads((FIXTURES / "param_extraction_corpus.json").read_text(encoding="utf-8"))
    for c in extraction["cases"]:
        out.append({"query": c["query"], "source_suite": "2b_extraction", "source_id": c["id"], "quick": c.get("quick", False)})

    inquire = json.loads((FIXTURES / "inquire_e2e_corpus.json").read_text(encoding="utf-8"))
    for c in inquire["cases"]:
        out.append({"query": c["query"], "source_suite": "2c_inquire_e2e", "source_id": c["id"], "quick": c.get("quick", False)})

    dispute = json.loads((FIXTURES / "dispute_narrowing_corpus.json").read_text(encoding="utf-8"))
    for c in dispute["cases"]:
        out.append({"query": c["turns"][0], "source_suite": "2d_dispute_narrowing_opening_turn",
                     "source_id": c["id"], "quick": c.get("quick", False)})

    decline = json.loads((FIXTURES / "decline_narrowing_corpus.json").read_text(encoding="utf-8"))
    for c in decline["cases"]:
        out.append({"query": c["turns"][0], "source_suite": "2e_decline_narrowing_opening_turn",
                     "source_id": c["id"], "quick": c.get("quick", False)})

    return out


# ---------------------------------------------------------------------------
# Instrumentation
# ---------------------------------------------------------------------------

def _install_timers():
    """Monkeypatch the exact names agents/pipeline.py bound at import time
    (from nodes.intent_node import intent_node, etc.) with timing wrappers.
    Returns (restore_fn, timings_dict, calls_dict)."""
    import agents.pipeline as pipeline_mod

    timings = {"intent_ms": None, "params_ms": None}
    calls = {"intent": 0, "params": 0}

    orig_intent = pipeline_mod.intent_node
    orig_params = pipeline_mod.parameter_node

    def _timed_intent(query):
        calls["intent"] += 1
        t0 = time.perf_counter()
        try:
            return orig_intent(query)
        finally:
            timings["intent_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    def _timed_params(*args, **kwargs):
        calls["params"] += 1
        t0 = time.perf_counter()
        try:
            return orig_params(*args, **kwargs)
        finally:
            timings["params_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    pipeline_mod.intent_node = _timed_intent
    pipeline_mod.parameter_node = _timed_params

    def restore():
        pipeline_mod.intent_node = orig_intent
        pipeline_mod.parameter_node = orig_params

    return restore, timings, calls


_STAGE_BY_STATUS = {
    "cancelled": "conversational_shortcircuit",
    "closed": "conversational_shortcircuit",
    "validation_error": "validation_gate",
    "error": "exception",
}


async def _run_one(runner, entry: dict) -> dict:
    from google.genai import types
    from agents.pipeline import run_pre_pipeline_for_session

    q = entry["query"]
    s = await runner.session_service.create_session(app_name=APP_NAME, user_id=USER_ID)
    msg = types.Content(role="user", parts=[types.Part(text=q)])

    rec: dict[str, Any] = {
        "query": q, "source_suite": entry["source_suite"], "source_id": entry["source_id"],
        "quick": bool(entry.get("quick", False)),
        "status": None, "resolution_stage": None, "extraction_source": None,
        "intent_ms": None, "params_ms": None, "model_ms": None, "total_ms": None,
        "zero_model_call": None, "error": None,
    }

    restore, timings, calls = _install_timers()
    t_total0 = time.perf_counter()
    try:
        result, delta = run_pre_pipeline_for_session(query=q, session=s)
    except Exception as e:
        restore()
        rec["status"] = "exception"
        rec["resolution_stage"] = "exception"
        rec["error"] = f"{e.__class__.__name__}: {e}"
        rec["total_ms"] = round((time.perf_counter() - t_total0) * 1000, 2)
        rec["zero_model_call"] = (calls["params"] == 0)
        return rec
    restore()
    rec["intent_ms"] = timings["intent_ms"]
    rec["params_ms"] = timings["params_ms"]
    status = result.get("status")
    rec["status"] = status

    if status != "ready":
        # Short-circuited before a model call. calls["intent"]==0 only for the
        # very top cancel/farewell/thanks phrase check (agents/pipeline.py
        # step 1/1a), which precedes intent_node entirely.
        if calls["intent"] == 0:
            rec["resolution_stage"] = "conversational_shortcircuit"
        elif status == "clarify" and calls["params"] == 0:
            rec["resolution_stage"] = "rag_clarify"
        elif status == "clarify":
            rec["resolution_stage"] = "extraction_then_clarify_no_model"
        else:
            rec["resolution_stage"] = _STAGE_BY_STATUS.get(status, status)
        if status in ("validation_error", "error"):
            rec["error"] = result.get("message")
        rec["zero_model_call"] = True
        rec["total_ms"] = round((time.perf_counter() - t_total0) * 1000, 2)
        return rec

    # status == "ready" -> exactly one live tool-selection model call follows.
    rec["zero_model_call"] = False

    if os.getenv("TRACE_RESPONSE"):
        trace = delta.get("pipeline_trace")
        if trace:
            rec["extraction_source"] = trace.get("extraction", {}).get("source")

    from google.adk.utils.context_utils import Aclosing
    t_model0 = time.perf_counter()
    try:
        async with Aclosing(runner.run_async(user_id=USER_ID, session_id=s.id, new_message=msg,
                                              state_delta=delta or None)) as agen:
            saw_tool = False
            async for ev in agen:
                for p in (ev.content.parts if ev.content else []):
                    if getattr(p, "function_call", None):
                        saw_tool = True
        rec["resolution_stage"] = "model_tool_selection" if saw_tool else "model_no_tool_call"
    except Exception as e:
        rec["error"] = f"{e.__class__.__name__}: {e}"
        rec["resolution_stage"] = "exception"
    rec["model_ms"] = round((time.perf_counter() - t_model0) * 1000, 2)
    rec["total_ms"] = round((time.perf_counter() - t_total0) * 1000, 2)
    return rec


async def run_all_async(quick_only: bool = False) -> list[dict]:
    from rag.warmup import warm_indexes
    from google.adk.runners import InMemoryRunner
    from agents.agent import root_agent
    os.environ["TRACE_RESPONSE"] = "1"
    warm_indexes()
    entries = _load_source_queries()
    if quick_only:
        entries = [e for e in entries if e.get("quick")]
    runner = InMemoryRunner(agent=root_agent, app_name=APP_NAME)
    out = []
    for e in entries:
        out.append(await _run_one(runner, e))
    await runner.close()
    return out


def run_all(quick_only: bool = False) -> tuple[list[dict], int, int]:
    rows = asyncio.run(run_all_async(quick_only=quick_only))
    ok = sum(1 for r in rows if r["resolution_stage"] not in ("exception",))
    return rows, ok, len(rows)


# ---------------------------------------------------------------------------
# pytest — offline sanity only (source fixtures load + flatten cleanly). The
# live full-corpus run is opt-in (python -m tests.test_full_pipeline_rollup)
# since it drives ~900 real turns against a live backend.
# ---------------------------------------------------------------------------

def test_source_queries_load_cleanly():
    entries = _load_source_queries()
    assert len(entries) > 500
    for e in entries:
        assert e["query"] and isinstance(e["query"], str)
        assert e["source_suite"]


if __name__ == "__main__":
    import sys
    rows, ok, total = run_all(quick_only="--quick" in sys.argv)
    from collections import Counter
    stage_counts = Counter(r["resolution_stage"] for r in rows)
    print("Resolution stage distribution:")
    for stage, n in stage_counts.most_common():
        print(f"  {stage:36s} {n:4d}  ({100*n/total:.1f}%)")
    print(f"\n=== {ok}/{total} resolved without an unhandled exception ===")
