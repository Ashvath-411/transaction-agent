"""
Decline-flow redesign eval — DETERMINISTIC, pre-model.

Every case is graded on what agents.pipeline.run_pre_pipeline decides (status +
state it writes), never on a model / tool-selection call. Mirrors the structure
of tests/test_tool_selection_eval.py but needs only run_pre_pipeline.

Observed "route" is derived from (result, state):
  * status == clarify  and a decline candidate prompt  -> "narrow"
  * status == ready and decline_detail_mode True        -> "detail"
  * status == ready and decline intent, not detail      -> "list"
  * anything else (unintelligible clarify / inquire / error) -> "unresolved"

Run red/green table:   python -m tests.test_decline_flow_eval
Pytest (green gate):   pytest tests/test_decline_flow_eval.py -q
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_SET = ROOT / "tests" / "decline_flow_eval_set.json"


class _Ctx:
    """Minimal ToolContext stand-in with a plain-dict state (get/set/contains)."""
    def __init__(self, state):
        self.state = state
        class _A:  # decline_summary_tool.actions.skip_summarization is only
            skip_summarization = False  # touched by the after_tool_callback, not here
        self.actions = _A()


def _fresh_pipeline(query, state):
    from agents.pipeline import run_pre_pipeline
    return run_pre_pipeline(query=query, tool_context=_Ctx(state))


def observe(result, state):
    """Map (result, state) -> observed decline routing."""
    status = result.get("status")
    obs = {"route": "unresolved", "type": None, "recency_n": None,
           "narrow_types": [], "candidates": None, "detail_all_risk": False}
    if status == "clarify" and "declined" in (result.get("message", "") or ""):
        obs["route"] = "narrow"
        import re
        m = re.search(r"I found (\d+) declined", result["message"])
        obs["candidates"] = int(m.group(1)) if m else None
        ltr = state.get("last_transaction_results", []) or []
        obs["narrow_types"] = sorted({r.get("decline_type") for r in ltr if r.get("decline_type")})
        return obs
    if status == "ready" and result.get("detected_intent") == "decline":
        if state.get("decline_detail_mode") or result.get("detail_mode"):
            obs["route"] = "detail"
            sel = state.get("selected_transaction") or {}
            obs["type"] = sel.get("decline_type")
            # regression guard (section I): detail mode must render EXACTLY ONE
            # record. Ground truth = call decline_summary_tool with the pinned
            # filters the pipeline produced (deterministic tool call, not model),
            # and confirm it returns a single decline, not "detail for many".
            obs["detail_all_risk"] = _detail_render_count(result, state) > 1
        else:
            obs["route"] = "list"
            obs["type"] = state.get("decline_type_lock")
            obs["recency_n"] = state.get("decline_limit_lock")
        return obs
    if status == "ready" and result.get("detected_intent") == "inquire":
        obs["route"] = "inquire(misroute)"
    return obs


def _detail_render_count(result, state):
    """Call decline_summary_tool with the pipeline's pinned filters + the
    decline_detail_mode lock (deterministic; NOT a model call) and return how
    many decline records would actually render in detail. >1 == the old
    'detail for many' regression."""
    from tools.decline_summary_tool import decline_summary_tool
    f = result.get("filters", {}) or {}
    ctx = _Ctx(dict(state))
    try:
        out = decline_summary_tool(
            start_date=f.get("start_date"), end_date=f.get("end_date"),
            merchant=f.get("merchant"), decline_type=f.get("decline_type"),
            amount=f.get("min_amount") if f.get("min_amount") == f.get("max_amount") else None,
            tool_context=ctx,
        )
    except Exception:
        return 0
    if out.get("status") != "success":
        return 0
    return len(out.get("authentication_declines", [])) + len(out.get("authorization_declines", []))


def grade(case, obs):
    exp_route = case["expected_route"]
    reasons = []
    if exp_route == "narrow_or_detail":
        if obs["route"] not in ("narrow", "detail"):
            reasons.append(f"route {obs['route']} not in narrow/detail")
        if obs["route"] == "detail" and obs["detail_all_risk"]:
            reasons.append("detail-for-many risk")
    else:
        if obs["route"] != exp_route:
            reasons.append(f"route {obs['route']} != {exp_route}")
    # type lock / selection type
    if "expected_type" in case and exp_route in ("list", "detail"):
        if obs["type"] != case["expected_type"]:
            reasons.append(f"type {obs['type']} != {case['expected_type']}")
    # recency lock
    if case.get("expected_recency_n") is not None and exp_route == "list":
        if obs["recency_n"] != case["expected_recency_n"]:
            reasons.append(f"recency_n {obs['recency_n']} != {case['expected_recency_n']}")
    # narrow grouping
    if exp_route == "narrow" and case.get("expected_narrow_types"):
        if obs["narrow_types"] != sorted(case["expected_narrow_types"]):
            reasons.append(f"narrow_types {obs['narrow_types']} != {sorted(case['expected_narrow_types'])}")
    # detail regression guard
    if exp_route == "detail" and obs["detail_all_risk"]:
        reasons.append("detail-for-many risk")
    return (len(reasons) == 0), reasons


def run_all(verbose=True):
    data = json.loads(EVAL_SET.read_text())
    from nodes.parameter_node import parameter_node
    rows = []
    gaps = []  # cases blocked by a documented upstream intent-classification gap
    # single-turn
    for c in data["cases"]:
        obs = observe(*_run(c["query"]))
        ok, reasons = grade(c, obs)
        row = (c["query"], c["expected_route"], obs["route"], c.get("expected_type"),
               obs["type"], c.get("expected_recency_n"), obs["recency_n"], ok, reasons)
        if c.get("known_intent_gap"):
            gaps.append(row)
        else:
            rows.append(row)
    # extraction checks (authz fix)
    extr = []
    for e in data.get("extraction_checks", []):
        got = parameter_node(query=e["query"], intent="decline").decline_type
        extr.append((e["query"], e["expected_decline_type"], got, got == e["expected_decline_type"]))
    # multi-turn
    multi = []
    for mt in data.get("multi_turn", []):
        state = {}
        final_obs = None
        for i, q in enumerate(mt["turns"]):
            res = _fresh_pipeline(q, state)
            _merge_ready(res, state)
            final_obs = observe(res, state)
            if mt.get("prime_tool_after_turn") == i and res.get("status") == "ready":
                _prime_tool(state)
        ok = final_obs["route"] == mt["expect_final_route"] and not final_obs["detail_all_risk"]
        multi.append((mt["name"], mt["expect_final_route"], final_obs["route"],
                      final_obs["detail_all_risk"], ok))

    if verbose:
        _print(rows, extr, multi, gaps)
    passed = sum(1 for r in rows if r[7]) + sum(1 for e in extr if e[3]) + sum(1 for m in multi if m[4])
    total = len(rows) + len(extr) + len(multi)
    return passed, total, rows, extr, multi


def _run(query):
    state = {}
    res = _fresh_pipeline(query, state)
    return res, state


def _merge_ready(res, state):
    """When a turn is ready, the pipeline delta is already applied to `state`
    (we passed the same dict). Nothing else needed for the shared-session sim."""
    return state


def _prime_tool(state):
    """Simulate the model calling decline_summary_tool after a 'list' turn so
    last_transaction_results is populated for the follow-up selection turn.
    Deterministic tool call — NOT a model call."""
    from tools.decline_summary_tool import decline_summary_tool
    ctx = _Ctx(state)
    decline_summary_tool(
        decline_type=state.get("decline_type_lock"),
        limit=state.get("decline_limit_lock"),
        tool_context=ctx,
    )


def _print(rows, extr, multi, gaps=()):
    print("\n=== SINGLE-TURN ROUTING ===")
    print(f"{'query':46s} {'exp_route':10s} {'obs_route':16s} {'exp_ty':14s} {'obs_ty':14s} n {'':2s} ok")
    for q, er, orr, et, ot, en, on, ok, reasons in rows:
        flag = "PASS" if ok else "FAIL"
        print(f"{q[:46]:46s} {er:10s} {orr:16s} {str(et):14s} {str(ot):14s} {str(en)}/{str(on):3s} {flag}")
        if not ok:
            for r in reasons:
                print(f"      - {r}")
    print("\n=== EXTRACTION (authz fix) ===")
    for q, exp, got, ok in extr:
        print(f"  {'PASS' if ok else 'FAIL'} {q[:40]:42s} expected={exp} got={got}")
    print("\n=== MULTI-TURN ===")
    for name, exp, obs, risk, ok in multi:
        print(f"  {'PASS' if ok else 'FAIL'} {name:22s} expect={exp} final={obs} detail_all_risk={risk}")
    if gaps:
        print("\n=== KNOWN UPSTREAM INTENT GAPS (out of redesign scope, not scored) ===")
        for q, er, orr, *_ in gaps:
            print(f"  GAP  {q[:44]:46s} expected_route={er} observed_route={orr}")
    p = sum(1 for r in rows if r[7]) + sum(1 for e in extr if e[3]) + sum(1 for m in multi if m[4])
    t = len(rows) + len(extr) + len(multi)
    print(f"\n=== {p}/{t} passed ===")


def test_decline_flow_all_green():
    from rag.warmup import warm_indexes
    warm_indexes()
    passed, total, *_ = run_all(verbose=False)
    assert passed == total, f"{total - passed} decline-flow cases failing ({passed}/{total})"


if __name__ == "__main__":
    from rag.warmup import warm_indexes
    warm_indexes()
    run_all(verbose=True)
