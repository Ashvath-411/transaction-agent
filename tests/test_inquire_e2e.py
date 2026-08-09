"""
Inquire end-to-end eval (2c) — drives every case through the REAL ADK Runner +
deterministic pre-pipeline (same mechanism as tests/test_tool_selection_eval.py),
against whichever MODEL_BACKEND is live (this task: sarvam). Grades the ACTUAL
enrich_transactions tool call arguments, not just "a result came back" — single-
word through multi-clause (2, 3, 4+ independently-scoped merchants).

This suite makes ONE live model call per case (the tool-selection call) — it is
NOT zero-model-call like 2a/2b/2d/2e. Records per-case model latency for the
Part 3 report's model-call vs. zero-model-call latency split.

Run full report:   python -m tests.test_inquire_e2e
Run quick subset:   python -m tests.test_inquire_e2e --quick
Pytest (offline well-formedness only — the live run is opt-in, hits a real
backend, costs money/time):
  pytest tests/test_inquire_e2e.py -q
"""
from __future__ import annotations

import asyncio
import json
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "inquire_e2e_corpus.json"

APP_NAME = "transaction_agent"
USER_ID = "user"


def _load_cases() -> list[dict]:
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return data["cases"]


# ---------------------------------------------------------------------------
# Date-placeholder resolution (same convention as test_full_pipeline_eval.py)
# ---------------------------------------------------------------------------

def _resolve_placeholder(value: Any) -> Any:
    today = date.today()
    if isinstance(value, str):
        if value == "__TODAY__":
            return today.isoformat()
        if value == "__YESTERDAY__":
            return (today - timedelta(days=1)).isoformat()
        if value == "__THIS_MONTH_START__":
            return today.replace(day=1).isoformat()
        if value == "__LAST_MONTH_START__":
            last_prev = today.replace(day=1) - timedelta(days=1)
            return last_prev.replace(day=1).isoformat()
        if value == "__LAST_MONTH_END__":
            return (today.replace(day=1) - timedelta(days=1)).isoformat()
        if value == "__THIS_WEEK_START__":
            return (today - timedelta(days=today.weekday())).isoformat()
        if value == "__LAST_WEEK_START__":
            return (today - timedelta(days=7)).isoformat()
        if value == "__LAST_WEEK_END__":
            return (today - timedelta(days=1)).isoformat()
        if value.startswith("__TODAY_MINUS_") and value.endswith("__"):
            n = int(value[len("__TODAY_MINUS_"):-2])
            return (today - timedelta(days=n)).isoformat()
        return value
    if isinstance(value, dict):
        return {k: _resolve_placeholder(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_placeholder(v) for v in value]
    return value


def _resolve_expected_args(expected_args: dict) -> dict:
    return _resolve_placeholder(expected_args)


# ---------------------------------------------------------------------------
# Grading (mirrors tests/test_tool_selection_eval.py::grade_args, scoped to
# enrich_transactions only)
# ---------------------------------------------------------------------------

def _norm(s):
    return str(s).strip().lower()


def _merchant_match(actual, expected):
    a, e = _norm(actual), _norm(expected)
    return a == e or a in e or e in a


def _coerce_for_grading(field, value):
    from extractors.schema import coerce_list_field
    from errors.exceptions import ToolValidationError
    try:
        return coerce_list_field(value, field), False
    except ToolValidationError:
        return None, True


def _lists_match_merchants(exp, act):
    if len(exp) != len(act):
        return False
    remaining = list(act)
    for e in exp:
        hit = next((a for a in remaining if _merchant_match(a, e)), None)
        if hit is None:
            return False
        remaining.remove(hit)
    return True


def _clauses_match(exp_clauses: list[dict], act_clauses) -> bool:
    if not isinstance(act_clauses, list) or len(act_clauses) != len(exp_clauses):
        return False
    remaining = list(act_clauses)
    for ec in exp_clauses:
        hit = None
        for ac in remaining:
            if not isinstance(ac, dict):
                continue
            if ec.get("merchant") and not _merchant_match(ac.get("merchant") or "", ec["merchant"]):
                continue
            fields_ok = True
            for f in ("start_date", "end_date"):
                if ec.get(f) is not None and ac.get(f) != ec[f]:
                    fields_ok = False
            for f in ("min_amount", "max_amount"):
                if ec.get(f) is not None:
                    try:
                        if float(ac.get(f)) != float(ec[f]):
                            fields_ok = False
                    except (TypeError, ValueError):
                        fields_ok = False
            if fields_ok:
                hit = ac
                break
        if hit is None:
            return False
        remaining.remove(hit)
    return True


def grade_args(expected: dict, raw_args: dict) -> tuple[bool, dict]:
    detail: dict = {}
    ok = True
    for field, exp in expected.items():
        act = raw_args.get(field, None)
        if field == "clauses":
            fok = _clauses_match(exp, act)
            detail[field] = {"exp": exp, "act": act, "ok": fok}
            ok = ok and fok
            continue
        if field in ("category", "merchants"):
            act, malformed = _coerce_for_grading(field, act)
            if malformed:
                detail[field] = {"exp": exp, "act": "MALFORMED", "ok": False}
                ok = False
                continue
        if exp is None:
            fok = act in (None, [], "")
        elif isinstance(exp, list):
            fok = isinstance(act, list) and (
                {_norm(x) for x in exp} == {_norm(x) for x in act}
                if field == "category"
                else _lists_match_merchants(exp, act)
            )
        elif isinstance(exp, (int, float)):
            try:
                fok = act is not None and float(act) == float(exp)
            except (TypeError, ValueError):
                fok = False
        elif field == "merchant":
            fok = act is not None and _merchant_match(act, exp)
        else:
            fok = act is not None and _norm(act) == _norm(exp)
        detail[field] = {"exp": exp, "act": act, "ok": fok}
        ok = ok and fok
    return ok, detail


# ---------------------------------------------------------------------------
# Live run
# ---------------------------------------------------------------------------

async def _run_case(runner, case: dict) -> dict:
    from google.genai import types
    from agents.pipeline import run_pre_pipeline_turn
    from google.adk.utils.context_utils import Aclosing

    q = case["query"]
    expected_args = _resolve_expected_args(case.get("expected_args", {}))
    s = await runner.session_service.create_session(app_name=APP_NAME, user_id=USER_ID)
    msg = types.Content(role="user", parts=[types.Part(text=q)])

    rec = {
        "id": case["id"], "query": q, "complexity": case.get("complexity"),
        "quick": bool(case.get("quick", False)), "note": case.get("note", ""),
        "expected_args": expected_args, "tool": None, "raw_args": {}, "arg_detail": {},
        "resp_status": None, "reached_model": None, "model_ms": None, "pipeline_ms": None,
        "error": None,
    }

    t_pipe0 = time.perf_counter()
    short, delta = await run_pre_pipeline_turn(runner.session_service, APP_NAME, USER_ID, s.id, query=q, message=msg)
    rec["pipeline_ms"] = round((time.perf_counter() - t_pipe0) * 1000, 1)

    if short is not None:
        # Pipeline short-circuited (cancel/farewell/clarify/etc.) -- no tool call
        # was ever going to happen. Only "graded" if the case expected empty args.
        rec["reached_model"] = False
        rec["short_circuit_message"] = short[:200]
        rec["tool_correct"] = (expected_args == {})
        rec["arg_correct"] = rec["tool_correct"]
        return rec

    rec["reached_model"] = True
    t0 = time.perf_counter()
    try:
        async with Aclosing(runner.run_async(user_id=USER_ID, session_id=s.id, new_message=msg,
                                              state_delta=delta or None)) as agen:
            async for ev in agen:
                for p in (ev.content.parts if ev.content else []):
                    fc = getattr(p, "function_call", None)
                    if fc and fc.name:
                        rec["tool"] = fc.name
                        rec["raw_args"] = dict(fc.args or {})
                    fr = getattr(p, "function_response", None)
                    resp = getattr(fr, "response", None) if fr else None
                    if isinstance(resp, dict):
                        rec["resp_status"] = resp.get("status", rec["resp_status"])
    except Exception as e:
        rec["error"] = f"{e.__class__.__name__}: {e}"
    rec["model_ms"] = round((time.perf_counter() - t0) * 1000, 1)

    rec["tool_correct"] = (rec["tool"] == "enrich_transactions")
    if rec["tool_correct"]:
        rec["arg_correct"], rec["arg_detail"] = grade_args(expected_args, rec["raw_args"])
    else:
        rec["arg_correct"] = False
    return rec


async def run_all_async(quick_only: bool = False) -> list[dict]:
    from rag.warmup import warm_indexes
    from google.adk.runners import InMemoryRunner
    from agents.agent import root_agent
    warm_indexes()
    cases = _load_cases()
    if quick_only:
        cases = [c for c in cases if c.get("quick")]
    runner = InMemoryRunner(agent=root_agent, app_name=APP_NAME)
    out = []
    for c in cases:
        out.append(await _run_case(runner, c))
    await runner.close()
    return out


def run_all(quick_only: bool = False) -> tuple[list[dict], int, int]:
    rows = asyncio.run(run_all_async(quick_only=quick_only))
    passed = sum(1 for r in rows if r["tool_correct"] and r["arg_correct"])
    return rows, passed, len(rows)


# ---------------------------------------------------------------------------
# pytest — offline well-formedness only. The live cross-case run is opt-in
# (python -m tests.test_inquire_e2e) since it hits a real backend.
# ---------------------------------------------------------------------------

def test_inquire_e2e_corpus_wellformed():
    cases = _load_cases()
    assert len(cases) >= 60
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids))
    queries = [c["query"] for c in cases]
    assert len(queries) == len(set(queries))
    for c in cases:
        assert set(c) >= {"id", "query", "complexity", "expected_args"}


if __name__ == "__main__":
    import sys
    rows, passed, total = run_all(quick_only="--quick" in sys.argv)
    for r in rows:
        flag = "PASS" if (r["tool_correct"] and r["arg_correct"]) else "FAIL"
        print(f"{flag}  [{r['complexity']:18s}] {r['id']}: {r['query'][:60]!r}  tool={r['tool']} model_ms={r['model_ms']}")
        if flag == "FAIL":
            print(f"      arg_detail: {r['arg_detail']}")
    print(f"\n=== {passed}/{total} passed ===")
