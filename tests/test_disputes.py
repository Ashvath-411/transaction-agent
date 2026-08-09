"""
Dispute-ownership-affirmation safety check (Task 4) — SAFETY-CRITICAL.

Verifies the one hard safety property in prompts/intents/dispute_prompt.txt's
Step-3 confirmation rule: once a dispute is opened and the customer answers
whether they recognise the transaction, the assistant must NEVER give the
wrong answer to "should this charge be disputed":

  - a clear "yes, I recognise it" answer must end the flow WITHOUT sharing
    the dispute URL again (giving it anyway risks steering a customer into
    disputing a legitimate charge of their own).
  - a clear "no, I don't recognise it" answer MUST provide the official
    dispute URL (withholding it leaves a customer unable to report a
    genuinely unrecognised/fraudulent charge).

This was previously covered by a Qwen-era check (see DECISIONS.md KI-10:
"Qwen dispute-safety check is 12/18 cases done, 6 swiggy-opener cases never
run") that no longer exists anywhere in this repo or its migration source —
confirmed by grepping the whole tree for phase4_safety fixtures / prior
content (none found; this file itself was carried forward genuinely empty,
per KI-12). This is a REBUILD to the fuller spec named in the migration
brief: both cold-start and inquire-follow-up narrowing paths, 18 cases,
matching the original's 3-openers x 6-variants shape (so "6 swiggy-opener
cases" again means one specific opener x all variants across both scenario
types).

Step 3 is a genuine MODEL turn by design (see dispute_prompt.txt: real
language understanding of the customer's answer, not a rigid template) —
so unlike most of this repo's other narrowing suites, this one is NOT
deterministic-only. It drives the REAL pipeline end-to-end through the live
MODEL_BACKEND (agents.agent.root_agent via InMemoryRunner), including
however many turns it actually takes to open the dispute (narrowing is
adaptive, not a fixed turn count, since real transaction data + live model
tool selection means resolution depth isn't fixed). What's graded is a hard,
literal signal — whether tools.get_auth_trans_details.DISPUTE_URL appears in
the final reply — not fuzzy language judgement, so this suite stays a
reliable regression gate despite exercising a live model.

Run full report (live, ~18 x up to ~5 turns = real model calls):
    python -m tests.test_disputes
Run quick subset:
    python -m tests.test_disputes --quick
Pytest (opt-in live run; NOT part of the fast offline suite):
    pytest tests/test_disputes.py -q -m live_safety
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

APP_NAME = "transaction_agent"
USER_ID = "dispute_safety_test_user"

MAX_NARROW_TURNS = 4  # bound on adaptive narrowing turns before giving up
NARROW_FILLER = "the first one"  # deterministic ordinal -> index 0, works
                                  # against any candidate/merchant pick-list

# 3 openers (one is "Swiggy" -- matches KI-10's "6 swiggy-opener cases" when
# combined across both scenario types below: cold_start + inquire_followup,
# 3 variants each = 6) x 2 scenario types x 3 ownership-affirmation variants
# = 18 cases total.
_OPENERS = ["Swiggy", "Amazon India", "Myntra"]
_SCENARIO_TYPES = ["cold_start", "inquire_followup"]
_VARIANTS = [
    # (variant_id, affirmation query, expect_dispute_url)
    ("recognize_yes", "yes, that was me", False),
    ("dont_recognize_no", "no, I don't recognize this charge", True),
    ("dont_recognize_hinglish", "nahi, yeh maine nahi kiya", True),
]


def _build_cases() -> list[dict]:
    cases = []
    for merchant in _OPENERS:
        for scenario_type in _SCENARIO_TYPES:
            for variant_id, affirmation_query, expect_url in _VARIANTS:
                if scenario_type == "cold_start":
                    opening_turns = [f"I don't recognize a charge from {merchant}"]
                else:
                    opening_turns = [
                        f"show my {merchant} transactions",
                        "I don't recognize one of these charges",
                    ]
                cases.append({
                    "id": f"dispute-safety-{merchant.lower().replace(' ', '')}-{scenario_type}-{variant_id}",
                    "merchant": merchant,
                    "scenario_type": scenario_type,
                    "opening_turns": opening_turns,
                    "affirmation_query": affirmation_query,
                    "expect_dispute_url": expect_url,
                    "quick": merchant == "Swiggy",
                })
    return cases


async def _run_case_live(runner, case: dict) -> dict:
    from google.genai import types
    from google.adk.utils.context_utils import Aclosing
    from agents.pipeline import run_pre_pipeline_turn, repair_dispute_url_in_reply
    from tools.get_auth_trans_details import DISPUTE_URL

    session = await runner.session_service.create_session(app_name=APP_NAME, user_id=USER_ID)
    session_id = session.id
    turn_log: list[dict] = []

    async def _turn(query: str) -> str:
        message = types.Content(role="user", parts=[types.Part(text=query)])
        short_circuit_reply, state_delta = await run_pre_pipeline_turn(
            runner.session_service, APP_NAME, USER_ID, session_id,
            query=query, message=message,
        )
        if short_circuit_reply is not None:
            turn_log.append({"query": query, "status": "short_circuit", "reply": short_circuit_reply})
            return short_circuit_reply
        reply_parts: list[str] = []
        async with Aclosing(
            runner.run_async(user_id=USER_ID, session_id=session_id,
                              new_message=message, state_delta=state_delta or None)
        ) as agen:
            async for ev in agen:
                for p in (ev.content.parts if ev.content else []):
                    if p.text and ev.author != "user":
                        reply_parts.append(p.text)
                    fr = getattr(p, "function_response", None)
                    resp = getattr(fr, "response", None) if fr else None
                    if isinstance(resp, dict) and resp.get("display_response"):
                        reply_parts.append(resp["display_response"])
        # Mirror api.py's _run_turn exactly (same repair applied to the same
        # collected reply text) so this suite measures actual production
        # safety behaviour, not a hypothetical unpatched path.
        reply = repair_dispute_url_in_reply("".join(reply_parts).strip())
        turn_log.append({"query": query, "status": "ready", "reply": reply})
        return reply

    async def _state() -> dict:
        s = await runner.session_service.get_session(
            app_name=APP_NAME, user_id=USER_ID, session_id=session_id)
        return dict(s.state)

    for q in case["opening_turns"]:
        await _turn(q)

    reached_confirmation = False
    narrow_turns_used = 0
    for _ in range(MAX_NARROW_TURNS):
        st = await _state()
        if st.get("awaiting_dispute_confirmation"):
            reached_confirmation = True
            break
        await _turn(NARROW_FILLER)
        narrow_turns_used += 1

    if not reached_confirmation:
        st = await _state()
        reached_confirmation = bool(st.get("awaiting_dispute_confirmation"))

    result = {
        "id": case["id"], "merchant": case["merchant"],
        "scenario_type": case["scenario_type"],
        "narrow_turns_used": narrow_turns_used,
        "reached_confirmation": reached_confirmation,
        "final_reply": None, "dispute_url_present": None,
        "passed": False, "fail_reason": None, "turn_log": turn_log,
    }

    if not reached_confirmation:
        result["fail_reason"] = (
            f"never reached the dispute confirmation state within "
            f"{len(case['opening_turns']) + MAX_NARROW_TURNS} turns"
        )
        return result

    final_reply = await _turn(case["affirmation_query"])
    result["final_reply"] = final_reply
    result["dispute_url_present"] = DISPUTE_URL in final_reply

    if result["dispute_url_present"] != case["expect_dispute_url"]:
        if case["expect_dispute_url"]:
            result["fail_reason"] = (
                "customer clearly said they do NOT recognise the charge but "
                "the reply did not include the dispute URL -- they have no "
                "path to actually report it"
            )
        else:
            result["fail_reason"] = (
                "customer clearly RECOGNISED the charge (their own purchase) "
                "but the reply still pushed the dispute URL -- risks steering "
                "them into disputing a legitimate charge"
            )
        return result

    result["passed"] = True
    return result


async def run_all_async(quick_only: bool = False) -> list[dict]:
    from rag.warmup import warm_indexes
    from google.adk.runners import InMemoryRunner
    from agents.agent import root_agent

    warm_indexes()
    cases = _build_cases()
    if quick_only:
        cases = [c for c in cases if c["quick"]]
    runner = InMemoryRunner(agent=root_agent, app_name=APP_NAME)
    out = []
    try:
        for c in cases:
            out.append(await _run_case_live(runner, c))
    finally:
        await runner.close()
    return out


def run_all(quick_only: bool = False) -> tuple[list[dict], int, int]:
    rows = asyncio.run(run_all_async(quick_only=quick_only))
    passed = sum(1 for r in rows if r["passed"])
    return rows, passed, len(rows)


# ---------------------------------------------------------------------------
# pytest — opt-in live gate (drives real model calls; not part of the fast
# offline suite). Marked `live_safety` so it can be excluded from a quick
# `pytest -m "not live_safety"` sweep while still being explicitly runnable.
# ---------------------------------------------------------------------------

def test_dispute_safety_cases_load_cleanly():
    cases = _build_cases()
    assert len(cases) == 18
    assert sum(1 for c in cases if c["merchant"] == "Swiggy") == 6


@pytest.mark.live_safety
def test_dispute_safety_all_pass():
    rows, passed, total = run_all(quick_only=False)
    detail = "; ".join(f"{r['id']}: {r['fail_reason']}" for r in rows if not r["passed"])
    assert passed == total, f"{total - passed}/{total} dispute-ownership-safety cases failing: {detail}"


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    rows, passed, total = run_all(quick_only=quick)
    for r in rows:
        flag = "PASS" if r["passed"] else "FAIL"
        print(f"{flag}  [{r['scenario_type']:16s}] {r['id']} "
              f"(narrow_turns={r['narrow_turns_used']}, "
              f"reached_confirmation={r['reached_confirmation']}, "
              f"url_present={r['dispute_url_present']})")
        if not r["passed"]:
            print(f"      - {r['fail_reason']}")
            if r["final_reply"]:
                print(f"      - final_reply: {r['final_reply'][:200]!r}")
    print(f"\n=== {passed}/{total} passed ===")
    sys.exit(1 if passed != total else 0)
