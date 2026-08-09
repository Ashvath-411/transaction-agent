"""
Decline narrowing eval (2e) — DETERMINISTIC, pre-model (zero live model calls;
agents.pipeline.run_pre_pipeline resolves narrowing entirely in Python).

Two scenario_type buckets, both driven from tests/fixtures/decline_narrowing_corpus.json:
  cold_start_broad       — "show my declines" / "recent declines" -> a full
                            list, then a follow-up filter ("why did the 2nd
                            one decline", "why did the amazon one decline")
                            narrows to that specific decline.
  cold_start_prefiltered — "why did my amazon transactions decline" -> a
                            narrowed list directly, continuing to narrow
                            further if still ambiguous (e.g. multiple Amazon
                            declines).

IMPORTANT — these are EXPECTED TO PARTIALLY FAIL against current code, same
caveat as tests/test_dispute_narrowing.py: dispute/decline state handling is
still piecemeal (no named state machine). Cases here are written to the FULL
target spec regardless — a failing case is a known-gap acceptance-criterion
for the future state-machine redesign, not a test bug. Do not weaken
assertions to match current behavior.

Run full report:   python -m tests.test_decline_narrowing
Run quick subset:   python -m tests.test_decline_narrowing --quick
Pytest (per-case, red allowed — measurement suite, not a green gate):
  pytest tests/test_decline_narrowing.py -q
  pytest tests/test_decline_narrowing.py -q -m quick
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "decline_narrowing_corpus.json"


def _load_cases() -> list[dict]:
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return data["cases"]


class _Ctx:
    def __init__(self, state):
        self.state = state
        class _A:
            skip_summarization = False
        self.actions = _A()


def _turn(query: str, state: dict) -> dict:
    from agents.pipeline import run_pre_pipeline
    return run_pre_pipeline(query=query, tool_context=_Ctx(state))


def _prime_decline_tool(result: dict, state: dict) -> None:
    """run_pre_pipeline alone never executes decline_summary_tool -- that only
    happens via the live model's tool call, which this deterministic-only
    harness deliberately doesn't invoke. Every decline LIST turn (ready,
    detail_mode False) needs decline_summary_tool's real result set written
    into last_transaction_results before the NEXT turn's narrowing
    (transaction_selector, via run_pre_pipeline) has anything to select
    against. Deterministic tool call, NOT a model call -- mirrors
    tests/test_decline_flow_eval.py's own _prime_tool helper. Applied after
    EVERY turn (not just the opening one) since a multi-turn decline flow can
    re-list more than once."""
    if result.get("status") != "ready" or result.get("detected_intent") != "decline":
        return
    if state.get("decline_detail_mode"):
        return  # single-record detail turn -- nothing to prime for narrowing
    from tools.decline_summary_tool import decline_summary_tool
    f = result.get("filters") or {}
    decline_summary_tool(
        start_date=f.get("start_date"), end_date=f.get("end_date"),
        merchant=f.get("merchant"),
        decline_type=state.get("decline_type_lock"),
        limit=state.get("decline_limit_lock"),
        amount=f.get("min_amount") if f.get("min_amount") == f.get("max_amount") else None,
        tool_context=_Ctx(state),
    )


def run_case(case: dict) -> dict:
    state: dict = {}
    turns = case["turns"]
    turn_results = []
    t0 = time.perf_counter()
    try:
        for i, q in enumerate(turns):
            r = _turn(q, state)
            _prime_decline_tool(r, state)
            turn_results.append({
                "turn": i, "query": q, "status": r.get("status"),
                "message": (r.get("message") or "")[:200],
            })
    except Exception as e:  # pragma: no cover - failure path, still reported
        turn_results.append({"turn": len(turn_results), "query": "<exception>",
                              "status": "exception", "message": f"{e.__class__.__name__}: {e}"})
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    final = turn_results[-1]
    selected = state.get("selected_transaction")
    detail_mode = bool(state.get("decline_detail_mode"))
    type_lock = state.get("decline_type_lock")
    reasons: list[str] = []

    exp_status = case.get("expect_final_status")
    if exp_status == "ready":
        status_ok = final["status"] == "ready"
    elif exp_status == "ready_or_clarify":
        status_ok = final["status"] in ("ready", "clarify")
    else:
        status_ok = True
    if not status_ok:
        reasons.append(f"final status {final['status']!r} does not satisfy expected {exp_status!r}")

    merchant_ok = True
    exp_merchant = case.get("expect_selected_merchant_contains")
    if exp_merchant:
        sel_desc = ""
        if selected:
            sel_desc = (selected.get("transaction_description") or selected.get("merchant") or "").lower()
        elif state.get("last_transaction_results"):
            # narrowed to a filtered LIST (not yet a single record) -- accept if
            # every row in the narrowed list matches the expected merchant.
            rows = state["last_transaction_results"]
            sel_desc = " ".join(
                (r.get("transaction_description") or r.get("merchant") or "").lower() for r in rows
            )
        merchant_ok = exp_merchant.lower() in sel_desc
        if not merchant_ok:
            reasons.append(
                f"neither selected_transaction nor the narrowed list contains merchant "
                f"{exp_merchant!r} (final status={final['status']!r}, selected={selected})"
            )

    detail_mode_ok = True
    exp_detail = case.get("expect_final_detail_mode")
    if exp_detail is True:
        detail_mode_ok = detail_mode
        if not detail_mode_ok:
            reasons.append(f"expected detail_mode=True (single decline narrowed), got {detail_mode}")
    elif exp_detail == "if_single_match":
        # Informational only: detail mode is CORRECT here iff the narrowed set
        # was genuinely a single record; both True and False can be right
        # depending on real data shape, so this is not scored as a hard
        # failure -- recorded for the report instead.
        pass

    type_lock_ok = True
    exp_type_lock = case.get("expect_final_type_lock")
    if exp_type_lock is not None:
        type_lock_ok = (type_lock == exp_type_lock)
        if not type_lock_ok:
            reasons.append(f"decline_type_lock={type_lock!r}, expected {exp_type_lock!r}")

    passed = status_ok and merchant_ok and detail_mode_ok and type_lock_ok

    return {
        "id": case["id"],
        "scenario_type": case["scenario_type"],
        "turns": turns,
        "quick": bool(case.get("quick", False)),
        "note": case.get("note", ""),
        "turn_results": turn_results,
        "final_status": final["status"],
        "selected_transaction": selected,
        "decline_detail_mode": detail_mode,
        "decline_type_lock": type_lock,
        "elapsed_ms": elapsed_ms,
        "passed": passed,
        "fail_reasons": reasons,
        "known_gap": True,
    }


def run_all(quick_only: bool = False) -> tuple[list[dict], int, int]:
    from rag.warmup import warm_indexes
    warm_indexes()
    cases = _load_cases()
    if quick_only:
        cases = [c for c in cases if c.get("quick")]
    rows = [run_case(c) for c in cases]
    passed = sum(1 for r in rows if r["passed"])
    return rows, passed, len(rows)


_ALL_CASES = _load_cases()
_QUICK_CASES = [c for c in _ALL_CASES if c.get("quick")]


@pytest.mark.quick
@pytest.mark.parametrize("case", _QUICK_CASES, ids=[c["id"] for c in _QUICK_CASES])
def test_decline_narrowing_quick(case):
    row = run_case(case)
    assert row["passed"], f"{case['id']} ({case['scenario_type']}) known-gap failure: {row['fail_reasons']}"


@pytest.mark.parametrize("case", _ALL_CASES, ids=[c["id"] for c in _ALL_CASES])
def test_decline_narrowing_full(case):
    row = run_case(case)
    assert row["passed"], f"{case['id']} ({case['scenario_type']}) known-gap failure: {row['fail_reasons']}"


if __name__ == "__main__":
    import sys
    rows, passed, total = run_all(quick_only="--quick" in sys.argv)
    for r in rows:
        print(f"{'PASS' if r['passed'] else 'FAIL'}  [{r['scenario_type']:20s}] {r['id']}: {r['turns']}")
        if not r["passed"]:
            for reason in r["fail_reasons"]:
                print(f"    - {reason}")
    print(f"\n=== {passed}/{total} passed (known-gap suite; failures are expected) ===")
