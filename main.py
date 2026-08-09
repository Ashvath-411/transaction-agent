"""
Custom interactive entrypoint for the HDFC transaction agent.

Behaves the same as `adk run agents`, with two additions:
  1. Prints a welcome message before the first prompt.
  2. Wraps each turn so that if a model call fails even after the
     Gemini client's built-in retries are exhausted (see retry_options
     in agents/agent.py), we print a friendly message and keep the
     session going instead of the whole process crashing with a
     traceback.

Run with:  python main.py
"""


import asyncio
import time

from google.genai import types
from google.genai.errors import APIError

from google.adk.runners import InMemoryRunner
from google.adk.utils.context_utils import Aclosing

from agents.agent import root_agent
from agents.pipeline import run_pre_pipeline_turn, repair_dispute_url_in_reply
from telemetry.traffic_log import log_production_traffic

import logging
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
)

APP_NAME = "transaction_agent"
USER_ID = "user"

WELCOME_MESSAGE = (
    "Welcome to your HDFC Bank Credit Card Assistant.\n"
    "You can ask about your transactions, declined payments, or raise a "
    "dispute. Type 'exit' to quit.\n"
)


def _print_event(event) -> None:
    author = event.author or "unknown"
    parts = event.content.parts if event.content else []
    text_parts = [p.text for p in parts if p.text]
    # Python-templated reply: "template" tools set skip_summarization, so the
    # final event is a function_response carrying display_response rather than
    # a model-generated text part.
    for p in parts:
        fr = getattr(p, "function_response", None)
        resp = getattr(fr, "response", None) if fr else None
        if isinstance(resp, dict) and resp.get("display_response"):
            text_parts.append(resp["display_response"])
    if text_parts:
        print(f"[{author}]: {repair_dispute_url_in_reply(''.join(text_parts))}")


async def _run_turn(
    runner: InMemoryRunner,
    session_id: str,
    message: types.Content,
    state_delta: dict | None = None,
) -> str | None:
    tool_selected = None
    async with Aclosing(
        runner.run_async(
            user_id=USER_ID,
            session_id=session_id,
            new_message=message,
            state_delta=state_delta or None,
        )
    ) as agen:
        async for event in agen:
            _print_event(event)
            for part in (event.content.parts if event.content else []):
                fc = getattr(part, "function_call", None)
                if fc is not None and getattr(fc, "name", None):
                    tool_selected = fc.name
    return tool_selected


async def main() -> None:
    # Warm all retrieval/extraction indexes once before the first turn so a
    # cold lazy build never races (P1) or stalls the first user query.
    from rag.warmup import warm_indexes
    warm_indexes()

    runner = InMemoryRunner(agent=root_agent, app_name=APP_NAME)
    session = await runner.session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
    )

    print(WELCOME_MESSAGE)

    while True:
        query = input("[user]: ")
        if not query or not query.strip():
            continue
        if query.strip().lower() == "exit":
            break

        message = types.Content(role="user", parts=[types.Part(text=query)])

        try:
            t = time.perf_counter()
            # Deterministic pre-pipeline runs first, in plain Python — no
            # model call. It only reaches the model at all when the pipeline
            # status is "ready".
            short_circuit_reply, state_delta = await run_pre_pipeline_turn(
                runner.session_service,
                APP_NAME,
                USER_ID,
                session.id,
                query=query,
                message=message,
            )
            state_delta = state_delta or {}
            tool_selected = None
            if short_circuit_reply is not None:
                print(f"[transaction_agent]: {short_circuit_reply}")
            else:
                tool_selected = await _run_turn(runner, session.id, message, state_delta=state_delta)
            print(f"[timing] total turn: {time.perf_counter() - t:.3f}s")
            log_production_traffic(
                query=query,
                intent_tier=state_delta.get("last_intent_tier"),
                final_intent=state_delta.get("last_detected_intent"),
                final_tool_called=tool_selected,
            )
        except APIError as e:
            print(
                f"[transaction_agent]: We apologise for the inconvenience. "
                f"Our systems are experiencing high traffic at the moment. "
                f"Please try again in a few moments."
            )
        except Exception as e:
            print(
                f"[transaction_agent]: Something went wrong handling that "
                f"({e.__class__.__name__}). Please try again."
            )

    await runner.close()


if __name__ == "__main__":
    asyncio.run(main())