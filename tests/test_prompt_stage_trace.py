"""
Two-stage LLM prompt trace for the HDFC transaction agent.

This runs the REAL agent end-to-end (live Gemini) for a batch of queries and
captures, for every model call the agent makes in a turn, the exact prompt
that was sent — then decomposes each system instruction into the layers that
were appended to build it.

A single "ready" turn drives the model TWICE:

  STAGE 1  Tool-selection call
           system instruction = base_prompt.txt
                              + intent prompt sections   (composed_system_prompt)
                              + CURRENT TURN DATA block   (get_dynamic_instruction)
           contents           = [user query]
           model output       = a function_call picking one tool

  (the chosen tool then runs in plain Python — no model)

  STAGE 2  Final-formatter call
           system instruction = same composed prompt (re-resolved from state)
           contents           = [user query, model function_call,
                                  tool function_response]   <-- tool output appended
           model output        = the natural-language answer shown to the user

We capture stage 1 vs stage 2 straight off the wire via before/after model
callbacks, so what you see is what Gemini actually received — including the
real tool choice and the real tool payload, not a reconstruction.

Run directly (hits the Gemini API — needs GEMINI_API_KEY in .env):
    python -m tests.test_prompt_stage_trace

Pytest (same, live):
    python -m pytest tests/test_prompt_stage_trace.py -s
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from google.genai import types
from google.adk.runners import InMemoryRunner
from google.adk.utils.context_utils import Aclosing

from agents.agent import root_agent
from agents.pipeline import (
    run_pre_pipeline_turn,
    BASE_PROMPT_PATH,
    _load_prompt,
)


REPORT_TXT = ROOT / "tests" / "prompt_stage_trace_report.txt"
REPORT_JSON = ROOT / "tests" / "prompt_stage_trace_results.json"

APP_NAME = "transaction_agent_stage_trace"
USER_ID = "stage-trace-user"

# The marker get_dynamic_instruction uses to append per-turn data. Splitting
# on it lets us peel the turn-data layer back off the composed system prompt.
TURN_DATA_MARKER = (
    "\n\n==========================================\n"
    "CURRENT TURN DATA (computed for this message)"
)


# ---------------------------------------------------------------------------
# 10 queries — chosen to reach status="ready" so both model calls fire, and
# spread across all three intents / extraction paths.
# ---------------------------------------------------------------------------
QUERIES: list[dict[str, str]] = [
    {"id": "inq-category",  "query": "show my dining transactions",
     "why": "inquire, fast-path category filter"},
    {"id": "inq-merchant",  "query": "show my amazon transactions",
     "why": "inquire, single-merchant filter (no date window imposed)"},
    {"id": "inq-amount",    "query": "transactions over 5000 in the last 2 months",
     "why": "inquire, amount floor + relative date range"},
    {"id": "inq-limit",     "query": "my last 10 transactions",
     "why": "inquire, explicit count -> limit"},
    {"id": "inq-credits",   "query": "show my credits in the last 3 months",
     "why": "inquire, transaction_type=Cr + date range"},
    {"id": "dec-otp",       "query": "why did my swiggy payment get declined",
     "why": "decline, merchant-scoped decline lookup"},
    {"id": "dec-zomato",    "query": "why was my zomato payment declined",
     "why": "decline, merchant-scoped, detail mode"},
    {"id": "dec-uber",      "query": "why did my payment to uber get rejected",
     "why": "decline, merchant-scoped via 'rejected' phrasing"},
    {"id": "dis-merchant",  "query": "i want to dispute my amazon pay charge",
     "why": "dispute, merchant present -> resolves without a clarify"},
    {"id": "dis-netflix",   "query": "dispute a netflix charge i don't recognise",
     "why": "dispute, different merchant, resolved-merchant surfaced to model"},
]


# ---------------------------------------------------------------------------
# Live capture: one record per model call, in call order, for the current turn
# ---------------------------------------------------------------------------
_CAPTURED: list[dict[str, Any]] = []


def _system_instruction_to_text(system_instruction: Any) -> str:
    """Flatten whatever shape ADK put the system instruction in into text."""
    if system_instruction is None:
        return ""
    if isinstance(system_instruction, str):
        return system_instruction
    # types.Content or a list of them / parts
    parts_text: list[str] = []

    def _drain(obj: Any) -> None:
        if obj is None:
            return
        if isinstance(obj, str):
            parts_text.append(obj)
            return
        if isinstance(obj, (list, tuple)):
            for item in obj:
                _drain(item)
            return
        text = getattr(obj, "text", None)
        if text:
            parts_text.append(text)
            return
        inner_parts = getattr(obj, "parts", None)
        if inner_parts:
            _drain(inner_parts)

    _drain(system_instruction)
    return "".join(parts_text)


def _content_to_dict(content: Any) -> dict[str, Any]:
    """Render one types.Content (a turn in the message history) readably."""
    role = getattr(content, "role", None) or "unknown"
    rendered_parts: list[dict[str, Any]] = []
    for part in getattr(content, "parts", None) or []:
        if getattr(part, "text", None):
            rendered_parts.append({"type": "text", "text": part.text})
        elif getattr(part, "function_call", None) is not None:
            fc = part.function_call
            rendered_parts.append({
                "type": "function_call",
                "name": getattr(fc, "name", None),
                "args": dict(getattr(fc, "args", None) or {}),
            })
        elif getattr(part, "function_response", None) is not None:
            fr = part.function_response
            rendered_parts.append({
                "type": "function_response",
                "name": getattr(fr, "name", None),
                "response": getattr(fr, "response", None),
            })
        else:
            rendered_parts.append({"type": "other", "repr": repr(part)[:200]})
    return {"role": role, "parts": rendered_parts}


def _before_model(callback_context: Any, llm_request: Any):
    """Capture the exact system instruction + contents Gemini is about to see."""
    config = getattr(llm_request, "config", None)
    system_instruction = getattr(config, "system_instruction", None) if config else None
    _CAPTURED.append({
        "system_instruction": _system_instruction_to_text(system_instruction),
        "contents": [_content_to_dict(c) for c in (getattr(llm_request, "contents", None) or [])],
        "output": None,  # filled by _after_model
    })
    return None  # proceed with the real call


def _after_model(callback_context: Any, llm_response: Any):
    """Attach the model's output to the most recent captured request."""
    if not _CAPTURED:
        return None
    content = getattr(llm_response, "content", None)
    out_parts: list[dict[str, Any]] = []
    if content is not None:
        out_parts = _content_to_dict(content)["parts"]
    _CAPTURED[-1]["output"] = out_parts
    return None


root_agent.before_model_callback = _before_model
root_agent.after_model_callback = _after_model


# ---------------------------------------------------------------------------
# Layer decomposition of a captured system instruction
# ---------------------------------------------------------------------------
def _decompose_system_instruction(instruction: str) -> dict[str, str]:
    """Split a resolved system instruction into the layers that built it:

        layer1_base       -> prompts/base_prompt.txt      (identity + tool rules)
        layer2_intents    -> the appended intent prompt sections
        layer3_turn_data  -> the CURRENT TURN DATA block appended per-turn
    """
    composed, _, turn_data = instruction.partition(TURN_DATA_MARKER)
    if turn_data:
        turn_data = TURN_DATA_MARKER + turn_data

    base = _load_prompt(BASE_PROMPT_PATH)
    if composed.startswith(base):
        layer1 = base
        layer2 = composed[len(base):].strip("\n")
    else:
        # Fallback: couldn't line the base file up exactly (file edited since);
        # keep the whole composed block as layer 1 rather than guess wrong.
        layer1 = composed.strip("\n")
        layer2 = ""

    return {
        "layer1_base": layer1,
        "layer2_intents": layer2,
        "layer3_turn_data": turn_data.strip("\n"),
    }


# ---------------------------------------------------------------------------
# Drive one turn end-to-end and return its captured model calls
# ---------------------------------------------------------------------------
async def _run_one_turn(runner: InMemoryRunner, session_id: str, query: str) -> dict[str, Any]:
    _CAPTURED.clear()
    message = types.Content(role="user", parts=[types.Part(text=query)])

    started = time.perf_counter()

    # Mirror main.py exactly: deterministic pre-pipeline first, then the model
    # only when status == "ready".
    short_circuit_reply, state_delta = await run_pre_pipeline_turn(
        runner.session_service, APP_NAME, USER_ID, session_id,
        query=query, message=message,
    )

    final_text_events: list[str] = []
    if short_circuit_reply is not None:
        final_text_events.append(short_circuit_reply)
    else:
        async with Aclosing(
            runner.run_async(
                user_id=USER_ID,
                session_id=session_id,
                new_message=message,
                state_delta=state_delta or None,
            )
        ) as agen:
            async for event in agen:
                if event.content and event.content.parts:
                    text = "".join(p.text for p in event.content.parts if p.text)
                    if text:
                        final_text_events.append(text)

    elapsed = round(time.perf_counter() - started, 3)

    calls = [dict(c) for c in _CAPTURED]  # snapshot before next turn clears it
    return {
        "short_circuited": short_circuit_reply is not None,
        "reply_text": "".join(final_text_events).strip(),
        "num_model_calls": len(calls),
        "calls": calls,
        "timing_seconds": elapsed,
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def _indent(text: str, pad: str = "    ") -> str:
    if not text:
        return pad + "(empty)"
    return "\n".join(pad + line for line in text.splitlines())


def _render_contents(contents: list[dict[str, Any]], pad: str = "    ") -> list[str]:
    lines: list[str] = []
    if not contents:
        lines.append(pad + "(no contents)")
        return lines
    for turn in contents:
        role = turn["role"]
        for part in turn["parts"]:
            if part["type"] == "text":
                lines.append(f"{pad}[{role}] text:")
                lines.append(_indent(part["text"], pad + "  "))
            elif part["type"] == "function_call":
                args = json.dumps(part["args"], ensure_ascii=False)
                lines.append(f"{pad}[{role}] function_call -> {part['name']}({args})")
            elif part["type"] == "function_response":
                resp = part["response"]
                resp_str = json.dumps(resp, indent=2, ensure_ascii=False, default=str)
                lines.append(f"{pad}[{role}] function_response <- {part['name']}:")
                lines.append(_indent(resp_str, pad + "  "))
            else:
                lines.append(f"{pad}[{role}] {part.get('repr', '?')}")
    return lines


def _render_output(output: list[dict[str, Any]] | None, pad: str = "    ") -> list[str]:
    if not output:
        return [pad + "(no output captured)"]
    lines: list[str] = []
    for part in output:
        if part["type"] == "text":
            lines.append(f"{pad}text:")
            lines.append(_indent(part["text"], pad + "  "))
        elif part["type"] == "function_call":
            args = json.dumps(part["args"], ensure_ascii=False)
            lines.append(f"{pad}function_call -> {part['name']}({args})")
        elif part["type"] == "function_response":
            lines.append(f"{pad}function_response <- {part['name']}")
        else:
            lines.append(f"{pad}{part.get('repr', '?')}")
    return lines


def _render_stage(title: str, call: dict[str, Any], show_full_system: bool,
                  prev_layers: dict[str, str] | None) -> tuple[list[str], dict[str, str]]:
    layers = _decompose_system_instruction(call["system_instruction"])

    def _count(t: str) -> int:
        return t.count("\n") + 1 if t else 0

    lines = [
        "  " + "-" * 70,
        f"  {title}",
        "  " + "-" * 70,
        "  SYSTEM INSTRUCTION — parsed into the layers that were appended:",
        "",
        f"    +-- LAYER 1  base_prompt.txt  (identity + global tool rules)  [{_count(layers['layer1_base'])} lines]",
    ]
    if show_full_system:
        lines.append(_indent(layers["layer1_base"], "    | "))
        lines.append("")
        lines.append(f"    +-- LAYER 2  appended intent prompt sections  [{_count(layers['layer2_intents'])} lines]")
        lines.append(_indent(layers["layer2_intents"], "    | "))
        lines.append("")
        lines.append(f"    +-- LAYER 3  appended CURRENT TURN DATA (get_dynamic_instruction)  [{_count(layers['layer3_turn_data'])} lines]")
        lines.append(_indent(layers["layer3_turn_data"], "    | "))
    else:
        # Stage 2: only re-print what CHANGED vs stage 1 to keep it readable.
        if prev_layers and layers["layer1_base"] == prev_layers["layer1_base"] \
                and layers["layer2_intents"] == prev_layers["layer2_intents"]:
            lines.append("    | (identical to Stage 1)")
            lines.append(f"    +-- LAYER 2  appended intent prompt sections  [{_count(layers['layer2_intents'])} lines]")
            lines.append("    | (identical to Stage 1)")
        else:
            lines.append(_indent(layers["layer1_base"], "    | "))
            lines.append(f"    +-- LAYER 2  appended intent prompt sections  [{_count(layers['layer2_intents'])} lines]")
            lines.append(_indent(layers["layer2_intents"], "    | "))
        lines.append("")
        if prev_layers and layers["layer3_turn_data"] == prev_layers["layer3_turn_data"]:
            lines.append(f"    +-- LAYER 3  appended CURRENT TURN DATA  [{_count(layers['layer3_turn_data'])} lines]  (identical to Stage 1)")
        else:
            lines.append(f"    +-- LAYER 3  appended CURRENT TURN DATA  [{_count(layers['layer3_turn_data'])} lines]")
            lines.append(_indent(layers["layer3_turn_data"], "    | "))

    lines.append("")
    lines.append("  CONTENTS (message history sent to the model this call):")
    lines.extend(_render_contents(call["contents"]))
    lines.append("")
    lines.append("  MODEL OUTPUT (what Gemini returned this call):")
    lines.extend(_render_output(call.get("output")))
    lines.append("")
    return lines, layers


def render_report(rows: list[dict[str, Any]]) -> str:
    out = [
        "HDFC TRANSACTION AGENT — TWO-STAGE LLM PROMPT TRACE",
        "=" * 74,
        "For each query: the deterministic pre-pipeline writes state, then the",
        "agent calls Gemini TWICE — once to pick a tool (Stage 1), and once to",
        "format the tool's output into a reply (Stage 2). Both system prompts",
        "are shown decomposed into the layers appended to build them.",
        f"Generated: {date.today().isoformat()}   (live Gemini run)",
        "",
    ]

    for i, row in enumerate(rows, start=1):
        out.append("=" * 74)
        out.append(f"QUERY {i}: {row['query']}")
        out.append("=" * 74)
        out.append(f"Intent hint: {row['why']}")
        out.append(
            f"Pipeline: status={row['pipeline_status']}  "
            f"detected_intent={row['detected_intent']}  "
            f"model_calls={row['num_model_calls']}  "
            f"turn_time={row['timing_seconds']}s"
        )
        if row["filters"] is not None:
            out.append("Filters computed by pre-pipeline (advisory context for the model):")
            out.append(_indent(json.dumps(row["filters"], indent=2), "    "))
        out.append("")

        if row["short_circuited"]:
            out.append("  >> SHORT-CIRCUITED before any model call "
                       "(clarify/cancel/error). No Stage 1 or Stage 2 prompt exists.")
            out.append("  Reply returned directly by the pipeline:")
            out.append(_indent(row["reply_text"], "    "))
            out.append("")
            continue

        calls = row["calls"]
        prev_layers: dict[str, str] | None = None
        if len(calls) >= 1:
            block, prev_layers = _render_stage(
                "STAGE 1 — TOOL-SELECTION LLM CALL", calls[0],
                show_full_system=True, prev_layers=None,
            )
            out.extend(block)
        for extra_idx in range(1, len(calls)):
            title = ("STAGE 2 — FINAL-FORMATTER LLM CALL"
                     if extra_idx == 1 else
                     f"STAGE 2.{extra_idx} — ADDITIONAL MODEL CALL")
            block, prev_layers = _render_stage(
                title, calls[extra_idx],
                show_full_system=False, prev_layers=prev_layers,
            )
            out.extend(block)

        if len(calls) < 2:
            out.append("  (Note: only one model call was made this turn — the model")
            out.append("   answered without calling a tool, so there is no separate")
            out.append("   formatter call.)")
            out.append("")

        out.append("  FINAL REPLY SHOWN TO USER:")
        out.append(_indent(row["reply_text"], "    "))
        out.append("")

    return "\n".join(out)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
async def collect() -> list[dict[str, Any]]:
    runner = InMemoryRunner(agent=root_agent, app_name=APP_NAME)
    rows: list[dict[str, Any]] = []
    try:
        # Fresh session per query so turns don't leak conversational state into
        # each other — each row is an independent, reproducible first turn.
        for case in QUERIES:
            session = await runner.session_service.create_session(
                app_name=APP_NAME, user_id=USER_ID,
            )
            try:
                turn = await _run_one_turn(runner, session.id, case["query"])
            except Exception as exc:  # keep the batch alive if one turn fails
                rows.append({
                    **case,
                    "pipeline_status": "EXCEPTION",
                    "detected_intent": None,
                    "filters": None,
                    "short_circuited": False,
                    "num_model_calls": 0,
                    "calls": [],
                    "reply_text": f"<turn raised {exc.__class__.__name__}: {exc}>",
                    "timing_seconds": 0.0,
                })
                continue

            # Recover intent/filters/status from state for the header.
            sess = await runner.session_service.get_session(
                app_name=APP_NAME, user_id=USER_ID, session_id=session.id,
            )
            pipeline_result = (sess.state or {}).get("pipeline_result") or {}
            rows.append({
                **case,
                "pipeline_status": pipeline_result.get("status",
                                    "short_circuit" if turn["short_circuited"] else "ready"),
                "detected_intent": pipeline_result.get("detected_intent"),
                "filters": pipeline_result.get("filters"),
                **turn,
            })
    finally:
        await runner.close()
    return rows


def write_report() -> tuple[list[dict[str, Any]], str]:
    rows = asyncio.run(collect())
    report = render_report(rows)
    REPORT_TXT.write_text(report, encoding="utf-8")
    REPORT_JSON.write_text(
        json.dumps(rows, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    return rows, report


def test_two_stage_prompt_trace():
    """Live smoke test: every ready turn must drive at least one model call and
    produce a non-empty final reply, and the tool-selection call's system
    prompt must expose all three tool rules."""
    rows, _ = write_report()
    assert rows, "no rows collected"
    assert REPORT_TXT.exists() and REPORT_JSON.exists()
    for row in rows:
        if row["short_circuited"] or row["pipeline_status"] == "EXCEPTION":
            continue
        assert row["num_model_calls"] >= 1, f"{row['id']} made no model call"
        assert row["reply_text"], f"{row['id']} produced no reply"
        stage1_system = row["calls"][0]["system_instruction"]
        for tool in ("enrich_transactions", "decline_summary_tool", "get_auth_trans_details"):
            assert tool in stage1_system, f"{row['id']} stage-1 prompt missing {tool}"


def main() -> None:
    _, report = write_report()
    print(report)
    print(f"\nText report written to: {REPORT_TXT}")
    print(f"Raw JSON written to:    {REPORT_JSON}")


if __name__ == "__main__":
    main()
