"""
Dispute narrowing eval (2d) — DETERMINISTIC, pre-model (zero live model calls;
agents.pipeline.run_pre_pipeline resolves narrowing entirely in Python).

Two scenario_type buckets, both driven from tests/fixtures/dispute_narrowing_corpus.json:
  cold_start       — dispute intent with no prior inquire context; the system
                      must recognise dispute intent, ask the customer to
                      describe the transaction, and keep narrowing across
                      multiple turns until exactly one transaction is selected.
  inquire_followup — the customer runs an inquire query first (gets a result
                      list), then says they want to dispute one of them. If
                      they give a filter, the system must narrow FROM the
                      inquire result (not re-query the DB from scratch).

IMPORTANT — these are EXPECTED TO PARTIALLY FAIL against current code. Per the
migration brief, dispute/decline state handling is still piecemeal (no named
state machine). These cases are written to the FULL target spec regardless —
a failing case here is a known-gap acceptance-criterion for the future
state-machine redesign, not a bug in the test. Do not weaken assertions to
match current behavior; the point of this suite is to measure the gap
honestly (see tests/reports/ for the classified pass/known-gap/unexpected
breakdown).

Run full report:  python -m tests.test_dispute_narrowing
Run quick subset:  python -m tests.test_dispute_narrowing --quick
Pytest (per-case, red allowed — this is a measurement suite, not a green gate):
  pytest tests/test_dispute_narrowing.py -q
  pytest tests/test_dispute_narrowing.py -q -m quick
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "dispute_narrowing_corpus.json"


def _load_cases() -> list[dict]:
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return data["cases"]


class _Ctx:
    """Minimal ToolContext stand-in with a plain-dict state (get/set/contains)."""
    def __init__(self, state):
        self.state = state
        class _A:
            skip_summarization = False
        self.actions = _A()


def _turn(query: str, state: dict) -> dict:
    from agents.pipeline import run_pre_pipeline
    return run_pre_pipeline(query=query, tool_context=_Ctx(state))


def _prime_inquire_tool(result: dict, state: dict) -> None:
    """run_pre_pipeline alone never executes enrich_transactions -- that only
    happens via the live model's tool call, which this deterministic-only
    harness deliberately doesn't invoke. For inquire_followup scenarios the
    customer's SECOND turn needs a real last_transaction_results list to
    narrow against, so simulate what the model would have triggered: call
    enrich_transactions directly with the pipeline's own resolved filters
    (deterministic tool call, NOT a model call -- mirrors
    tests/test_decline_flow_eval.py's _prime_tool)."""
    if result.get("status") != "ready" or result.get("detected_intent") != "inquire":
        return
    from tools.enrich_transactions import enrich_transactions
    f = result.get("filters") or {}
    enrich_transactions(
        start_date=f.get("start_date"), end_date=f.get("end_date"),
        merchant=f.get("merchant"), merchants=f.get("merchants"),
        category=f.get("category"), transaction_type=f.get("transaction_type"),
        min_amount=f.get("min_amount"), max_amount=f.get("max_amount"),
        sort_by=f.get("sort_by", "transaction_date"), sort_order=f.get("sort_order", "DESC"),
        limit=f.get("limit"), is_specific_query=result.get("is_specific_query", False),
        clauses=f.get("clauses"), tool_context=_Ctx(state),
    )


def run_case(case: dict) -> dict:
    """Run one multi-turn scenario end to end, return a full report row.

    Instruments agents.pipeline._dispute_db_fallback (the ONLY path that
    re-queries the DB mid-dispute-flow instead of narrowing the already-loaded
    last_transaction_results) so inquire_followup cases can report whether
    narrowing actually stayed scoped to the inquire result or silently fell
    back to a fresh DB query.
    """
    import agents.pipeline as pipeline_mod

    state: dict = {}
    turns = case["turns"]
    turn_results = []
    inquire_snapshot: list[dict] | None = None
    fallback_calls = {"n": 0}

    orig_fallback = pipeline_mod._dispute_db_fallback

    def _spy_fallback(*args, **kwargs):
        fallback_calls["n"] += 1
        return orig_fallback(*args, **kwargs)

    pipeline_mod._dispute_db_fallback = _spy_fallback
    t0 = time.perf_counter()
    try:
        for i, q in enumerate(turns):
            r = _turn(q, state)
            if case["scenario_type"] == "inquire_followup" and i == 0:
                _prime_inquire_tool(r, state)
            turn_results.append({
                "turn": i, "query": q, "status": r.get("status"),
                "message": (r.get("message") or "")[:200],
            })
            if case["scenario_type"] == "inquire_followup" and i == 0:
                inquire_snapshot = list(state.get("last_transaction_results", []))
    except Exception as e:  # pragma: no cover - failure path, still reported
        turn_results.append({"turn": len(turn_results), "query": "<exception>",
                              "status": "exception", "message": f"{e.__class__.__name__}: {e}"})
    finally:
        pipeline_mod._dispute_db_fallback = orig_fallback
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    final = turn_results[-1]
    selected = state.get("selected_transaction")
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
        merchant_ok = exp_merchant.lower() in sel_desc
        if not merchant_ok:
            reasons.append(
                f"selected_transaction merchant {sel_desc!r} does not contain "
                f"{exp_merchant!r} (final status={final['status']!r}, selected={selected})"
            )

    narrowed_from_inquire = None
    if case.get("expect_narrowed_from_inquire_result"):
        if inquire_snapshot:
            member = selected is not None and selected in inquire_snapshot
            narrowed_from_inquire = bool(member or fallback_calls["n"] == 0)
            if not narrowed_from_inquire:
                reasons.append(
                    f"dispute follow-up appears to have re-queried from scratch instead of "
                    f"narrowing the inquire result (db_fallback invoked {fallback_calls['n']}x, "
                    f"final selection not a member of the original inquire list)"
                )
        else:
            reasons.append("inquire turn produced no last_transaction_results to narrow from")
            narrowed_from_inquire = False

    passed = status_ok and merchant_ok and (narrowed_from_inquire is not False)

    return {
        "id": case["id"],
        "scenario_type": case["scenario_type"],
        "turns": turns,
        "quick": bool(case.get("quick", False)),
        "note": case.get("note", ""),
        "turn_results": turn_results,
        "final_status": final["status"],
        "selected_transaction": selected,
        "narrowed_from_inquire_result": narrowed_from_inquire,
        "db_fallback_invocations": fallback_calls["n"],
        "elapsed_ms": elapsed_ms,
        "passed": passed,
        "fail_reasons": reasons,
        "known_gap": True,  # every case in this suite is a documented known-gap area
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


# ---------------------------------------------------------------------------
# pytest entry points — per-case, red allowed (measurement suite, see module
# docstring: this suite is EXPECTED to have known-gap failures against
# current code; do not "fix" a failing case here by weakening its assertion).
# ---------------------------------------------------------------------------

_ALL_CASES = _load_cases()
_QUICK_CASES = [c for c in _ALL_CASES if c.get("quick")]


@pytest.mark.quick
@pytest.mark.parametrize("case", _QUICK_CASES, ids=[c["id"] for c in _QUICK_CASES])
def test_dispute_narrowing_quick(case):
    row = run_case(case)
    assert row["passed"], f"{case['id']} ({case['scenario_type']}) known-gap failure: {row['fail_reasons']}"


@pytest.mark.parametrize("case", _ALL_CASES, ids=[c["id"] for c in _ALL_CASES])
def test_dispute_narrowing_full(case):
    row = run_case(case)
    assert row["passed"], f"{case['id']} ({case['scenario_type']}) known-gap failure: {row['fail_reasons']}"


if __name__ == "__main__":
    import sys
    rows, passed, total = run_all(quick_only="--quick" in sys.argv)
    for r in rows:
        print(f"{'PASS' if r['passed'] else 'FAIL'}  [{r['scenario_type']:16s}] {r['id']}: {r['turns']}")
        if not r["passed"]:
            for reason in r["fail_reasons"]:
                print(f"    - {reason}")
    print(f"\n=== {passed}/{total} passed (known-gap suite; failures are expected) ===")
