"""
Prompt/state composition trace for the final Gemini agent instruction.

Run directly:
    python -m tests.test_prompt_composition_trace

Pytest:
    python -m pytest tests/test_prompt_composition_trace.py
"""

from __future__ import annotations

import copy
import json
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from google.adk.sessions.session import Session

from agents.pipeline import get_dynamic_instruction, run_pre_pipeline_for_session


REPORT_TXT = ROOT / "tests" / "prompt_composition_trace_report.txt"
REPORT_JSON = ROOT / "tests" / "prompt_composition_trace_results.json"


TRACE_CASES: list[dict[str, Any]] = [
    {
        "id": "fast-inquire",
        "query": "show my dining transactions",
        "why": "Fast-path-resolved transaction inquiry; final prompt should contain advisory detected_intent and filters, not next_action.",
    },
    {
        "id": "gemini-fallback",
        "query": "not a dispute, just show amazon",
        "why": "Parameter extraction falls back to Gemini, but final routing should still be left to the LLM.",
    },
    {
        "id": "decline",
        "query": "otp failed declines",
        "why": "Decline case; prompt must include decline tool rules without hard-coding the decline tool call.",
    },
    {
        "id": "dispute",
        "query": "i want to dispute an amazon charge",
        "why": "Dispute case; prompt must include dispute tool rules and selected context when available.",
    },
    {
        "id": "cancel",
        "query": "cancel",
        "why": "Short-circuit case; no final model prompt should be composed or sent.",
    },
]


class _Context:
    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _state_changes(before: dict[str, Any], delta: dict[str, Any]) -> dict[str, Any]:
    changes = {}
    for key, new_value in delta.items():
        old_value = before.get(key, "<missing>")
        if key not in before or old_value != new_value:
            changes[key] = {
                "old": _jsonable(old_value),
                "new": _jsonable(new_value),
            }
    return changes


def _contains_old_routing(prompt: str, result: dict[str, Any]) -> bool:
    serialized = json.dumps(result, sort_keys=True)
    return any(
        marker in prompt or marker in serialized
        for marker in (
            "next_action",
            "Follow next_action",
            "Call exactly the tool it names",
        )
    )


def collect_prompt_trace() -> list[dict[str, Any]]:
    state: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []

    for index, case in enumerate(TRACE_CASES, start=1):
        before = copy.deepcopy(state)
        session = Session(
            id=f"prompt-trace-{index}",
            appName="transaction_agent_prompt_trace",
            userId="prompt-trace-user",
            state=copy.deepcopy(state),
        )

        started = time.perf_counter()
        result, delta = run_pre_pipeline_for_session(case["query"], session)
        elapsed = round(time.perf_counter() - started, 6)

        after = copy.deepcopy(before)
        after.update(delta)
        state.update(delta)

        if result.get("status") == "ready":
            final_prompt = get_dynamic_instruction(_Context(after))
            prompt_sent = True
        else:
            final_prompt = "no prompt composed/sent here"
            prompt_sent = False

        pipeline_result = after.get("pipeline_result")
        old_routing_present = _contains_old_routing(final_prompt, result)
        advisory_payload_present = (
            not prompt_sent
            or (
                '"detected_intent"' in final_prompt
                and '"intent_confidence"' in final_prompt
                and '"routing_guidance"' in final_prompt
            )
        )

        rows.append(
            {
                "id": case["id"],
                "query": case["query"],
                "why": case["why"],
                "status": result.get("status"),
                "timing_seconds": elapsed,
                "state_delta": _state_changes(before, delta),
                "pipeline_result": _jsonable(pipeline_result),
                "prompt_sent": prompt_sent,
                "final_system_prompt": final_prompt,
                "checks": {
                    "old_hard_coded_routing_absent": not old_routing_present,
                    "advisory_payload_present_when_ready": advisory_payload_present,
                    "all_tool_rules_available_when_ready": (
                        not prompt_sent
                        or all(
                            tool in final_prompt
                            for tool in (
                                "enrich_transactions",
                                "decline_summary_tool",
                                "get_auth_trans_details",
                            )
                        )
                    ),
                },
            }
        )

    return rows


def render_prompt_trace(rows: list[dict[str, Any]]) -> str:
    lines = [
        "HDFC Transaction Agent Prompt Composition Trace",
        "=" * 72,
        "Purpose: show exactly what state is written by the pre-pipeline and what system prompt get_dynamic_instruction composes for the final model turn.",
        f"Generated: {date.today().isoformat()}",
        "",
    ]

    for row in rows:
        lines.extend(
            [
                f"[{row['id']}] {row['query']}",
                "-" * 72,
                f"Why: {row['why']}",
                f"Pipeline status: {row['status']} | prompt_sent={row['prompt_sent']} | timing={row['timing_seconds']}s",
                "",
                "State delta written by run_pre_pipeline_for_session:",
                json.dumps(row["state_delta"], indent=2, sort_keys=True),
                "",
                "Pipeline result visible to get_dynamic_instruction:",
                json.dumps(row["pipeline_result"], indent=2, sort_keys=True),
                "",
                "Prompt composition checks:",
                json.dumps(row["checks"], indent=2, sort_keys=True),
                "",
                "Literal final system prompt:",
                row["final_system_prompt"],
                "",
            ]
        )

    return "\n".join(lines)


def write_prompt_trace() -> tuple[list[dict[str, Any]], str]:
    rows = collect_prompt_trace()
    report = render_prompt_trace(rows)
    REPORT_TXT.write_text(report, encoding="utf-8")
    REPORT_JSON.write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
    return rows, report


def test_prompt_composition_uses_advisory_routing_contract():
    rows, _report = write_prompt_trace()
    assert rows
    assert all(row["checks"]["old_hard_coded_routing_absent"] for row in rows)
    assert all(row["checks"]["advisory_payload_present_when_ready"] for row in rows)
    assert all(row["checks"]["all_tool_rules_available_when_ready"] for row in rows)
    assert REPORT_TXT.exists()
    assert REPORT_JSON.exists()


def main() -> None:
    _rows, report = write_prompt_trace()
    print(report)
    print(f"Text report written to: {REPORT_TXT}")
    print(f"Raw JSON written to: {REPORT_JSON}")


if __name__ == "__main__":
    main()
