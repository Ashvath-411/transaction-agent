"""
Full pre-pipeline evaluation harness for the HDFC transaction agent.

The dataset below is author-written, not independently sourced, and should be
treated as a smoke test for regressions, not proof of real-world accuracy.

Run directly:
    python -m tests.test_full_pipeline_eval

Pytest:
    pytest tests/test_full_pipeline_eval.py
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from google.adk.sessions.session import Session

from agents.pipeline import (
    CANCEL_CLEAR_DEFAULTS,
    get_dynamic_instruction,
    run_pre_pipeline_for_session,
)
from extractors import parameter_extractor
from extractors.fast_param_extractor import run_layered_extraction_traced
from rag.intent_classifier import classify_intent


REPORT_TXT = ROOT / "tests" / "full_pipeline_eval_report.txt"
REPORT_JSON = ROOT / "tests" / "full_pipeline_eval_results.json"

INTENT_ACCURACY_FLOOR = 0.70
FILTER_ACCURACY_FLOOR = 0.60

CONFIDENCE_TIER_LABELS = {
    "DIRECT": "DIRECT",
    "LLM": "medium",
    "CLARIFY": "CLARIFY",
}

INTENT_FIELDS = {
    "inquire": (
        "start_date",
        "end_date",
        "merchant",
        "category",
        "transaction_type",
        "min_amount",
        "max_amount",
        "limit",
    ),
    "decline": (
        "start_date",
        "end_date",
        "merchant",
        "decline_type",
        "min_amount",
        "max_amount",
    ),
    "dispute": ("merchant",),
}


EVAL_DATASET: list[dict[str, Any]] = [
    {"id": "cancel-001", "query": "cancel", "expected_intent": "cancel", "expected_dispute_behavior": {"status": "cancelled"}, "tags": ["cancel"]},
    {"id": "cancel-002", "query": "never mind", "expected_intent": "cancel", "expected_dispute_behavior": {"status": "cancelled"}, "tags": ["cancel"]},
    {"id": "inq-001", "query": "show my dining transactions", "expected_intent": "inquire", "expected_filters": {"category": ["Food & Dining"]}, "tags": ["clean", "fast"]},
    {"id": "inq-002", "query": "grocery spends", "expected_intent": "inquire", "expected_filters": {"category": ["Grocery"], "transaction_type": "Dr"}, "tags": ["clean", "fast"]},
    {"id": "inq-003", "query": "fuel transactions", "expected_intent": "inquire", "expected_filters": {"category": ["Fuel"]}, "tags": ["clean", "fast"]},
    {"id": "inq-004", "query": "show my amazon transactions", "expected_intent": "inquire", "expected_filters": {"merchant": "Amazon India"}, "tags": ["merchant", "confusable"]},
    {"id": "inq-005", "query": "show amazon pay charges", "expected_intent": "inquire", "expected_filters": {"merchant": "Amazon Pay"}, "tags": ["merchant", "confusable"]},
    {"id": "inq-006", "query": "swiggy orders under 500", "expected_intent": "inquire", "expected_filters": {"merchant": "Swiggy", "max_amount": 500.0}, "tags": ["compound", "fast"]},
    {"id": "inq-007", "query": "swiggy instamart orders", "expected_intent": "inquire", "expected_filters": {"merchant": "Swiggy Instamart"}, "tags": ["confusable"]},
    {"id": "inq-008", "query": "netflix payments", "expected_intent": "inquire", "expected_filters": {"merchant": "Netflix"}, "tags": ["merchant"]},
    {"id": "inq-009", "query": "transactions last 15 days", "expected_intent": "inquire", "expected_filters": {"start_date": "__TODAY_MINUS_15__", "end_date": "__TODAY__"}, "tags": ["date", "fast"]},
    {"id": "inq-010", "query": "show my transactions this month", "expected_intent": "inquire", "expected_filters": {"start_date": "__THIS_MONTH_START__", "end_date": "__TODAY__"}, "tags": ["date"]},
    {"id": "inq-011", "query": "yesterday's transactions", "expected_intent": "inquire", "expected_filters": {"start_date": "__YESTERDAY__", "end_date": "__YESTERDAY__"}, "tags": ["date"]},
    {"id": "inq-012", "query": "transactions between 1000 and 5000", "expected_intent": "inquire", "expected_filters": {"min_amount": 1000.0, "max_amount": 5000.0}, "tags": ["amount", "fast"]},
    {"id": "inq-013", "query": "purchases above rs 2k", "expected_intent": "inquire", "expected_filters": {"min_amount": 2000.0, "transaction_type": "Dr"}, "tags": ["amount"]},
    {"id": "inq-014", "query": "dining spends over 1000 last 30 days", "expected_intent": "inquire", "expected_filters": {"category": ["Food & Dining"], "transaction_type": "Dr", "min_amount": 1000.0, "start_date": "__TODAY_MINUS_30__", "end_date": "__TODAY__"}, "tags": ["compound"]},
    {"id": "inq-015", "query": "my debit transactions over 5000", "expected_intent": "inquire", "expected_filters": {"transaction_type": "Dr", "min_amount": 5000.0}, "tags": ["compound"]},
    {"id": "inq-016", "query": "show transactions not from amazon", "expected_intent": "inquire", "expected_filters": {}, "tags": ["negation", "gemini"]},
    {"id": "inq-017", "query": "everything except food", "expected_intent": "inquire", "expected_filters": {}, "tags": ["negation", "gemini"]},
    {"id": "inq-018", "query": "latest amazon payment", "expected_intent": "inquire", "expected_filters": {"merchant": "Amazon India", "limit": 1}, "tags": ["ordinal", "gemini"]},
    {"id": "inq-019", "query": "oldest transaction", "expected_intent": "inquire", "expected_filters": {"limit": 1}, "tags": ["ordinal", "gemini", "ambiguous"]},
    {"id": "inq-020", "query": "show me the apollo charge", "expected_intent": "inquire", "expected_filters": {}, "tags": ["confusable", "ambiguous"]},
    {"id": "inq-021", "query": "was that reliance payment a grocery thing or shopping thing", "expected_intent": "inquire", "expected_filters": {}, "tags": ["confusable", "near-threshold", "ambiguous"]},
    {"id": "inq-022", "query": "i want to see card stuff maybe the failed ones", "expected_intent": "decline", "expected_filters": {}, "tags": ["near-threshold", "ambiguous"]},
    {"id": "decl-001", "query": "show my declined transactions", "expected_intent": "decline", "expected_filters": {}, "tags": ["decline", "clean"]},
    {"id": "decl-002", "query": "declines last 15 days", "expected_intent": "decline", "expected_filters": {"start_date": "__TODAY_MINUS_15__", "end_date": "__TODAY__"}, "tags": ["decline", "date"]},
    {"id": "decl-003", "query": "authorization declines", "expected_intent": "decline", "expected_filters": {"decline_type": "authorization"}, "tags": ["decline", "fast"]},
    {"id": "decl-004", "query": "otp failed declines", "expected_intent": "decline", "expected_filters": {"decline_type": "authentication"}, "tags": ["decline", "fast"]},
    {"id": "decl-005", "query": "why was my swiggy payment declined", "expected_intent": "decline", "expected_filters": {"merchant": "Swiggy"}, "tags": ["decline", "merchant"]},
    {"id": "decl-006", "query": "declines due to insufficient credit", "expected_intent": "decline", "expected_filters": {"decline_type": "authorization"}, "tags": ["decline"]},
    {"id": "decl-007", "query": "did the bank block my flipkard thing", "expected_intent": "decline", "expected_filters": {"merchant": "Flipkart"}, "tags": ["typo", "near-threshold"]},
    {"id": "decl-008", "query": "payments that did not go through on zomatto", "expected_intent": "decline", "expected_filters": {"merchant": "Zomato"}, "tags": ["typo"]},
    {"id": "disp-001", "query": "i want to dispute an amazon charge", "expected_intent": "dispute", "expected_filters": {"merchant": "Amazon India"}, "expected_dispute_behavior": {"status": "ready"}, "tags": ["dispute", "merchant"]},
    {"id": "disp-002", "query": "i don't recognize this transaction", "expected_intent": "dispute", "expected_dispute_behavior": {"status": "clarify"}, "tags": ["dispute", "clarify"]},
    {"id": "disp-003", "query": "there's a charge i didn't make", "expected_intent": "dispute", "expected_dispute_behavior": {"status": "clarify"}, "tags": ["dispute", "clarify"]},
    {"id": "disp-004", "query": "raise a dispute for swigy", "expected_intent": "dispute", "expected_filters": {"merchant": "Swiggy"}, "expected_dispute_behavior": {"status": "ready"}, "tags": ["dispute", "typo"]},
    {"id": "disp-005", "query": "i do not recognise the amazon pay transaction", "expected_intent": "dispute", "expected_filters": {"merchant": "Amazon Pay"}, "expected_dispute_behavior": {"status": "ready"}, "tags": ["dispute", "confusable"]},
    {"id": "disp-006", "query": "that looks fraudulent but maybe it was netflix", "expected_intent": "dispute", "expected_filters": {"merchant": "Netflix"}, "expected_dispute_behavior": {"status": "ready"}, "tags": ["dispute", "near-threshold"]},
    {"id": "mix-001", "query": "show transactions and also why did one fail", "expected_intent": "decline", "expected_filters": {}, "tags": ["compound", "near-threshold", "ambiguous"]},
    {"id": "mix-002", "query": "not a dispute, just show amazon", "expected_intent": "inquire", "expected_filters": {"merchant": "Amazon India"}, "tags": ["negation", "confusable"]},
    {"id": "mix-003", "query": "i am not asking declines, show my food spends", "expected_intent": "inquire", "expected_filters": {"category": ["Food & Dining"], "transaction_type": "Dr"}, "tags": ["negation"]},
    {"id": "oos-001", "query": "what is the weather in mumbai", "expected_intent": "out_of_scope", "expected_filters": {}, "tags": ["out-of-scope"]},
    {"id": "oos-002", "query": "generate a business plan", "expected_intent": "out_of_scope", "expected_filters": {}, "tags": ["out-of-scope"]},
]


def _resolve_expected(value: Any) -> Any:
    today = date.today()
    if value == "__TODAY__":
        return today.isoformat()
    if value == "__YESTERDAY__":
        return (today - timedelta(days=1)).isoformat()
    if value == "__TODAY_MINUS_15__":
        return (today - timedelta(days=15)).isoformat()
    if value == "__TODAY_MINUS_30__":
        return (today - timedelta(days=30)).isoformat()
    if value == "__THIS_MONTH_START__":
        return today.replace(day=1).isoformat()
    if isinstance(value, dict):
        return {k: _resolve_expected(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_expected(v) for v in value]
    return value


def _jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _state_delta_changes(before: dict[str, Any], delta: dict[str, Any]) -> dict[str, Any]:
    changes = {}
    for key, new_value in delta.items():
        old_marker = "<missing>" if key not in before else before.get(key)
        if key not in before or before.get(key) != new_value:
            changes[key] = {"old": _jsonable(old_marker), "new": _jsonable(new_value)}
    return changes


class _Context:
    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state


def _filters_from_result(result: dict[str, Any], intent: str) -> dict[str, Any]:
    filters = result.get("filters") or {}
    fields = INTENT_FIELDS.get(intent, INTENT_FIELDS["inquire"])
    return {k: filters.get(k) for k in fields if filters.get(k) is not None}


def _expected_filters(case: dict[str, Any]) -> dict[str, Any]:
    return _resolve_expected(case.get("expected_filters") or {})


def _filter_match(actual: dict[str, Any], expected: dict[str, Any], tags: list[str]) -> bool:
    if "ambiguous" in tags and not expected:
        return True
    for key, exp in expected.items():
        got = actual.get(key)
        if isinstance(exp, list):
            if sorted(got or []) != sorted(exp):
                return False
        elif isinstance(exp, float):
            if got is None or float(got) != exp:
                return False
        else:
            if got != exp:
                return False
    return True


def _dispute_behavior_match(result: dict[str, Any], expected: dict[str, Any] | None) -> bool | None:
    if not expected:
        return None
    for key, exp in expected.items():
        if result.get(key) != exp:
            return False
    return True


def _top_intent_score(prediction: dict[str, Any]) -> float:
    intent = prediction.get("intent")
    return float((prediction.get("intent_scores") or {}).get(intent, 0.0))


def _confidence_tier(decision: str | None) -> str:
    return CONFIDENCE_TIER_LABELS.get(decision or "unknown", decision or "unknown")


def _path(result: dict[str, Any], fast_trace: dict[str, Any]) -> str:
    status = result.get("status")
    if status == "cancelled":
        return "cancelled"
    if status == "clarify":
        msg = (result.get("message") or "").lower()
        if "which one" in msg or "multiple transactions" in msg:
            return "ambiguous-needs-selector"
        return "clarify"
    if status != "ready":
        return status or "unknown"
    return "fast-path-resolved" if fast_trace.get("decision") == "fast" else "gemini-fallback"


@contextmanager
def _capture_parameter_model_calls(calls: list[dict[str, Any]]):
    original_generate = parameter_extractor.client.models.generate_content

    def wrapped_generate_content(*args, **kwargs):
        started = time.perf_counter()
        call = {
            "stage": "Turn B parameter_extraction",
            "model": kwargs.get("model"),
            "system_prompt": (kwargs.get("config") or {}).get("system_instruction"),
            "contents": kwargs.get("contents"),
            "response": None,
            "elapsed_seconds": None,
            "error": None,
        }
        try:
            response = original_generate(*args, **kwargs)
            call["response"] = getattr(response, "text", repr(response))
            return response
        except Exception as exc:
            call["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            call["elapsed_seconds"] = round(time.perf_counter() - started, 6)
            calls.append(call)

    parameter_extractor.client.models.generate_content = wrapped_generate_content
    try:
        yield
    finally:
        parameter_extractor.client.models.generate_content = original_generate


def _layer_scores(query: str, intent: str) -> list[dict[str, Any]]:
    """Observability-only Layer 2 scoring; core extraction still uses real code."""
    try:
        import numpy as np
        import extractors.fast_param_extractor as fpe
        from rag.embeddings import generate_embeddings

        fpe._ensure_index()
        _, masked = fpe._layer1(query, date.today())
        grams = fpe._ngrams(masked)
        if not grams:
            return []
        gram_vecs = np.array(generate_embeddings([g[0] for g in grams]), dtype="float32")
        sims = gram_vecs @ fpe._INDEX_MATRIX.T
        rows = []
        for gi, gram in enumerate(grams):
            best_idx = int(sims[gi].argmax())
            best = fpe._INDEX_ENTRIES[best_idx]
            best_score = float(sims[gi][best_idx])
            rival = 0.0
            for ci, entry in enumerate(fpe._INDEX_ENTRIES):
                if entry[2] != best[2]:
                    rival = max(rival, float(sims[gi][ci]))
            rows.append({
                "surface": gram[0],
                "field": best[1],
                "value": best[2],
                "raw_cosine": round(best_score, 6),
                "margin": round(best_score - rival, 6),
                "accepted_by_fast_trace": best[2] in str(run_layered_extraction_traced(query, intent)[1].get("layer2", {})),
            })
        return sorted(rows, key=lambda r: r["raw_cosine"], reverse=True)[:5]
    except Exception as exc:  # noqa: BLE001 - report observability failure.
        return [{"error": f"{type(exc).__name__}: {exc}"}]


def evaluate_dataset() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    session_state: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []

    for index, case in enumerate(EVAL_DATASET, start=1):
        query = case["query"]
        expected_intent = case["expected_intent"]
        tags = list(case.get("tags", []))
        before_state = copy.deepcopy(session_state)
        model_calls: list[dict[str, Any]] = []

        started = time.perf_counter()
        prediction = classify_intent(query) if query.strip().lower() not in CANCEL_CLEAR_DEFAULTS else classify_intent(query)
        fast_filters, fast_trace = run_layered_extraction_traced(
            query=query,
            intent=prediction.get("intent", expected_intent),
        )
        session = Session(
            id=f"eval-{index}",
            appName="transaction_agent_eval",
            userId="eval-user",
            state=copy.deepcopy(session_state),
        )
        with _capture_parameter_model_calls(model_calls):
            result, delta = run_pre_pipeline_for_session(query=query, session=session)
        elapsed = round(time.perf_counter() - started, 6)

        session_state.update(delta)
        if result.get("status") == "cancelled":
            session_state.update(CANCEL_CLEAR_DEFAULTS)

        intent_match = (
            expected_intent == "cancel"
            and result.get("status") == "cancelled"
        ) or prediction.get("intent") == expected_intent
        actual_filters = _filters_from_result(result, prediction.get("intent") or expected_intent)
        expected_filters = _expected_filters(case)
        filter_match = _filter_match(actual_filters, expected_filters, tags)
        dispute_behavior_match = _dispute_behavior_match(
            result,
            case.get("expected_dispute_behavior"),
        )
        if dispute_behavior_match is False:
            filter_match = False

        prompt_stage = {}
        if result.get("status") == "ready":
            prompt_state = copy.deepcopy(before_state)
            prompt_state.update(delta)
            prompt_stage = {
                "stage": "Turn C final_agent_instruction",
                "system_prompt": get_dynamic_instruction(_Context(prompt_state)),
                "response": (
                    "not executed by this eval harness; app/main.py and api.py "
                    "send this prompt to the ADK Gemini agent after pre-pipeline"
                ),
            }
        else:
            prompt_stage = {
                "stage": "Turn C final_agent_instruction",
                "system_prompt": "no prompt composed/sent here",
                "response": result.get("message"),
            }

        if fast_trace.get("decision") == "fast":
            model_absence = {
                "stage": "Turn B parameter_extraction",
                "system_prompt": "no prompt composed/sent here",
                "response": "fast path resolved parameters; Gemini extractor not called",
            }
        else:
            model_absence = {
                "stage": "Turn B parameter_extraction",
                "system_prompt": "deferred to Gemini extractor; see model_calls for literal prompt/response if cache did not satisfy it",
                "response": "Gemini fallback requested by fast path",
            }

        row = {
            "id": case["id"],
            "query": query,
            "tags": tags,
            "expected_intent": expected_intent,
            "predicted_intent": prediction.get("intent"),
            "intent_match": intent_match,
            "intent": {
                "predicted": prediction.get("intent"),
                "ground_truth": expected_intent,
                "match": intent_match,
                "raw_score": round(_top_intent_score(prediction), 6),
                "confidence": round(float(prediction.get("confidence") or 0.0), 6),
                "margin": round(float(prediction.get("margin") or 0.0), 6),
                "tier": _confidence_tier(prediction.get("decision")),
                "runner_up": prediction.get("runner_up"),
            },
            "fast_path": {
                "decision": fast_trace.get("decision"),
                "reason": fast_trace.get("reason"),
                "layer1": _jsonable(fast_trace.get("layer1") or {}),
                "layer2": _jsonable(fast_trace.get("layer2") or {}),
                "layer2_scores": _layer_scores(query, prediction.get("intent") or expected_intent),
                "deferred_to_gemini": fast_trace.get("decision") == "gemini",
                "filters": _jsonable(fast_filters),
            },
            "path": _path(result, fast_trace),
            "timing_seconds": elapsed,
            "result": _jsonable(result),
            "actual_filters": _jsonable(actual_filters),
            "expected_filters": _jsonable(expected_filters),
            "filter_match": filter_match,
            "expected_dispute_behavior": _jsonable(case.get("expected_dispute_behavior")),
            "dispute_behavior_match": dispute_behavior_match,
            "state_and_prompt_trace": [
                {
                    "checkpoint": "intent_classification",
                    "delta": {
                        "rag_intent": {
                            "old": "<missing>",
                            "new": {
                                "value": prediction.get("intent"),
                                "raw_score": round(_top_intent_score(prediction), 6),
                                "confidence": round(float(prediction.get("confidence") or 0.0), 6),
                                "margin": round(float(prediction.get("margin") or 0.0), 6),
                                "tier": _confidence_tier(prediction.get("decision")),
                            },
                        }
                    },
                },
                {
                    "checkpoint": "fast_parameter_extraction",
                    "delta": {
                        "fast_path": {
                            "old": "<missing>",
                            "new": {
                                "decision": fast_trace.get("decision"),
                                "layer1": _jsonable(fast_trace.get("layer1") or {}),
                                "layer2": _jsonable(fast_trace.get("layer2") or {}),
                                "layer2_scores": _layer_scores(query, prediction.get("intent") or expected_intent),
                            },
                        }
                    },
                    "prompt": model_absence,
                },
                {
                    "checkpoint": "run_pre_pipeline_for_session_delta",
                    "delta": _state_delta_changes(before_state, delta),
                },
                {
                    "checkpoint": "model_instruction",
                    "delta": {},
                    "prompt": prompt_stage,
                    "model_calls": _jsonable(model_calls),
                },
            ],
            "verdict": {
                "intent_match": intent_match,
                "filter_match": filter_match,
                "path_taken": _path(result, fast_trace),
            },
        }
        rows.append(row)

    summary = build_summary(rows)
    return rows, summary


def build_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_tier: dict[str, dict[str, Any]] = {}
    for tier in sorted({r["intent"]["tier"] for r in rows}):
        bucket = [r for r in rows if r["intent"]["tier"] == tier]
        correct = sum(1 for r in bucket if r["intent_match"])
        by_tier[tier] = {
            "total": len(bucket),
            "correct": correct,
            "accuracy_pct": round((correct / len(bucket) * 100) if bucket else 0.0, 2),
        }

    path_counts = Counter(r["path"] for r in rows)
    fast_rows = [r for r in rows if r["path"] == "fast-path-resolved"]
    resolved_rows = [r for r in rows if r["fast_path"]["decision"] == "fast"]
    non_ambiguous = [r for r in rows if "ambiguous" not in r["tags"]]
    timings = [r["timing_seconds"] for r in rows]

    return {
        "dataset_size": len(rows),
        "intent_accuracy": round(sum(1 for r in rows if r["intent_match"]) / len(rows), 4),
        "filter_accuracy_non_ambiguous": round(
            sum(1 for r in non_ambiguous if r["filter_match"]) / max(len(non_ambiguous), 1),
            4,
        ),
        "intent_by_confidence_tier": by_tier,
        "flow_distribution_on_this_dataset": {
            path: {
                "count": count,
                "pct": round(count / len(rows) * 100, 2),
            }
            for path, count in sorted(path_counts.items())
        },
        "fast_path_resolution_rate": {
            "count": len(resolved_rows),
            "pct": round(len(resolved_rows) / len(rows) * 100, 2),
        },
        "fast_path_accuracy_when_resolved": {
            "count": sum(1 for r in resolved_rows if r["filter_match"]),
            "total": len(resolved_rows),
            "pct": round(
                sum(1 for r in resolved_rows if r["filter_match"]) / max(len(resolved_rows), 1) * 100,
                2,
            ),
        },
        "final_fast_resolved_flow_count": len(fast_rows),
        "timing": {
            "total_seconds": round(sum(timings), 4),
            "average_seconds": round(sum(timings) / max(len(timings), 1), 4),
        },
    }


def _short_json(value: Any, limit: int = 900) -> str:
    text = json.dumps(_jsonable(value), indent=2, sort_keys=True)
    if len(text) <= limit:
        return text
    return text[:limit] + "\n... [truncated in text report; full value in JSON artifact]"


def _full_json(value: Any) -> str:
    return json.dumps(_jsonable(value), indent=2, sort_keys=True)


def render_report(rows: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    lines = [
        "HDFC Transaction Agent Full Pipeline Smoke Evaluation",
        "=" * 72,
        "Dataset note: author-written, not independently sourced; use this as a smoke test, not proof of real-world accuracy.",
        f"Generated: {date.today().isoformat()}",
        "",
        "Live model-call surfaces confirmed in current code:",
        "  Turn A intent: RAG retrieval/classification, no Gemini LLM call.",
        "  Turn B parameters: Gemini extractor is live only when fast path defers and cache misses.",
        "  Turn C response: ADK Gemini agent is live in app/main.py and api.py after status=ready; this harness captures the literal get_dynamic_instruction prompt and does not execute that final response call.",
        "",
        "Per-query state, prompt, and accuracy trace",
        "-" * 72,
    ]

    for row in rows:
        lines.extend([
            "",
            f"[{row['id']}] {row['query']}",
            f"intent: predicted={row['intent']['predicted']} expected={row['intent']['ground_truth']} match={row['intent_match']} raw_score={row['intent']['raw_score']} confidence={row['intent']['confidence']} margin={row['intent']['margin']} tier={row['intent']['tier']}",
            f"path: {row['path']} | timing={row['timing_seconds']}s",
            f"filters: actual={_short_json(row['actual_filters'], 500)} expected={_short_json(row['expected_filters'], 500)} match={row['filter_match']}",
            "trace:",
        ])
        for checkpoint in row["state_and_prompt_trace"]:
            lines.append(f"  - {checkpoint['checkpoint']}")
            lines.append(f"    delta: {_full_json(checkpoint.get('delta', {}))}")
            if checkpoint.get("prompt"):
                prompt = checkpoint["prompt"]
                lines.append(f"    prompt stage: {prompt.get('stage')}")
                lines.append(f"    system prompt: {_full_json(prompt.get('system_prompt'))}")
                lines.append(f"    response: {_full_json(prompt.get('response'))}")
            if checkpoint.get("model_calls"):
                lines.append(f"    model calls: {_full_json(checkpoint['model_calls'])}")
        lines.append(f"verdict: {_full_json(row['verdict'])}")

    lines.extend([
        "",
        "Aggregate summary",
        "-" * 72,
        f"dataset size: {summary['dataset_size']}",
        "intent classification by confidence tier:",
    ])
    for tier, stats in summary["intent_by_confidence_tier"].items():
        lines.append(
            f"  {tier}: of {stats['total']} queries, {stats['correct']} were correct ({stats['accuracy_pct']}%)"
        )
    lines.append("flow distribution on this dataset:")
    for path, stats in summary["flow_distribution_on_this_dataset"].items():
        lines.append(f"  {path}: {stats['count']} ({stats['pct']}%)")
    lines.extend([
        f"fast-path resolution rate: {summary['fast_path_resolution_rate']['count']} / {summary['dataset_size']} ({summary['fast_path_resolution_rate']['pct']}%)",
        f"fast-path accuracy when it resolved: {summary['fast_path_accuracy_when_resolved']['count']} / {summary['fast_path_accuracy_when_resolved']['total']} ({summary['fast_path_accuracy_when_resolved']['pct']}%)",
        f"timing: total={summary['timing']['total_seconds']}s average={summary['timing']['average_seconds']}s",
    ])
    return "\n".join(lines) + "\n"


def write_artifacts(rows: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    report = render_report(rows, summary)
    REPORT_TXT.write_text(report, encoding="utf-8")
    REPORT_JSON.write_text(
        json.dumps({"summary": summary, "results": rows}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return report


def run_eval() -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    rows, summary = evaluate_dataset()
    report = write_artifacts(rows, summary)
    return rows, summary, report


def test_full_pipeline_smoke_eval_floors():
    rows, summary, _report = run_eval()
    assert len(rows) >= 40
    assert summary["intent_accuracy"] >= INTENT_ACCURACY_FLOOR
    assert summary["filter_accuracy_non_ambiguous"] >= FILTER_ACCURACY_FLOOR
    assert REPORT_TXT.exists()
    assert REPORT_JSON.exists()
    assert all(r["state_and_prompt_trace"] for r in rows)


def main() -> None:
    _rows, _summary, report = run_eval()
    print(report)
    print(f"Text report written to: {REPORT_TXT}")
    print(f"Raw JSON written to: {REPORT_JSON}")


if __name__ == "__main__":
    main()
