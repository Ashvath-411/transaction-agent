"""
live_multiturn_probe.py — drives the REAL agent exactly like api.py's /chat
endpoint (same InMemoryRunner, same root_agent, same
run_pre_pipeline_turn/_run_turn split) across a scripted multi-turn
conversation, in ONE session, with NO manual cancel/reset injected between
turns. Prints a full transcript (each turn's input, whether it short-circuited
in the deterministic pipeline or reached the live model, which tool was
called, and the actual reply).

Unlike tests/test_dispute_flow_eval.py / test_decline_flow_eval.py (which
drive agents.pipeline.run_pre_pipeline directly, with zero model calls), this
exercises the full live path including real MODEL_BACKEND calls — written for
the 2026-08-06 dispute/decline narrowing verification pass (see DECISIONS.md)
where several bugs only reproduced through the live model's actual tool
selection, not the deterministic pipeline layer alone.

Usage:  python -m scripts.live_multiturn_probe "case name" "turn 1" "turn 2" ...
"""
import asyncio
import sys
import time
import uuid

from google.genai import types
from google.adk.runners import InMemoryRunner
from google.adk.utils.context_utils import Aclosing

from agents.agent import root_agent
from agents.pipeline import run_pre_pipeline_turn, repair_dispute_url_in_reply

APP_NAME = "live_probe"


async def _run_turn(runner, session_id, adk_session_id, message, state_delta=None):
    reply_parts = []
    run_meta = {"tool_selected": None, "response_stage": "model-formatted"}
    async with Aclosing(
        runner.run_async(
            user_id=session_id, session_id=adk_session_id,
            new_message=message, state_delta=state_delta or None,
        )
    ) as agen:
        async for event in agen:
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.text and event.author == "transaction_agent":
                        reply_parts.append(part.text)
                        continue
                    fc = getattr(part, "function_call", None)
                    if fc is not None and getattr(fc, "name", None):
                        run_meta["tool_selected"] = fc.name
                        run_meta["tool_args"] = dict(fc.args) if fc.args else {}
                        continue
                    fr = getattr(part, "function_response", None)
                    resp = getattr(fr, "response", None) if fr else None
                    if isinstance(resp, dict) and resp.get("display_response"):
                        reply_parts.append(resp["display_response"])
                        run_meta["response_stage"] = "python-templated"
    reply = repair_dispute_url_in_reply("".join(reply_parts).strip())
    return reply, run_meta


async def run_case(case_name: str, turns: list[str]) -> None:
    from rag.warmup import warm_indexes
    warm_indexes()

    runner = InMemoryRunner(agent=root_agent, app_name=APP_NAME)
    session_id = str(uuid.uuid4())
    session = await runner.session_service.create_session(app_name=APP_NAME, user_id=session_id)
    adk_session_id = session.id

    print(f"\n{'=' * 78}\nCASE: {case_name}\n{'=' * 78}")
    for i, q in enumerate(turns, start=1):
        message = types.Content(role="user", parts=[types.Part(text=q)])
        t0 = time.perf_counter()
        short_circuit_reply, state_delta = await run_pre_pipeline_turn(
            runner.session_service, APP_NAME, session_id, adk_session_id,
            query=q, message=message,
        )
        state_delta = state_delta or {}
        if short_circuit_reply is not None:
            reply = short_circuit_reply
            path = "SHORT-CIRCUIT (pipeline only, no model call)"
        else:
            reply, run_meta = await _run_turn(runner, session_id, adk_session_id, message, state_delta=state_delta)
            path = f"MODEL TURN -> tool={run_meta.get('tool_selected')} stage={run_meta.get('response_stage')}"
        dt = (time.perf_counter() - t0) * 1000
        print(f"\n--- Turn {i} [{dt:.0f}ms] ---")
        print(f"Customer: {q}")
        print(f"[{path}]")
        print(f"Agent: {reply}")

    await runner.close()


async def main() -> None:
    args = sys.argv[1:]
    if not args:
        print('usage: python -m scripts.live_multiturn_probe "<case_name>" "<turn1>" ["<turn2>" ...]')
        return
    case_name, *turns = args
    await run_case(case_name, turns)


if __name__ == "__main__":
    asyncio.run(main())
