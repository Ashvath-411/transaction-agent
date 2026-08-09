"""
api.py — FastAPI backend for the HDFC Transaction Agent chat UI.

This mirrors the session/runner setup in main.py (same InMemoryRunner,
same root_agent) and reuses its retry/error-handling behaviour so that
a model call failing after the Gemini client's built-in retries
(see retry_options in agents/agent.py) surfaces as a friendly reply
instead of a 500.

Run with:  uvicorn api:app --reload --port 8000
Then open: http://localhost:8000
"""

import logging
import os
import time
import uuid
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from google.genai import types
from google.genai.errors import APIError
from google.adk.runners import InMemoryRunner
from google.adk.utils.context_utils import Aclosing

from agents.agent import root_agent
from agents.pipeline import run_pre_pipeline_turn, repair_dispute_url_in_reply
from telemetry.traffic_log import log_production_traffic

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("transaction_agent.api")

APP_NAME = "transaction_agent"

FRIENDLY_BUSY_MESSAGE = (
    "We apologise for the inconvenience. Our systems are experiencing "
    "high traffic at the moment. Please try again in a few moments."
)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# One runner, sessions keyed by our own session_id -> ADK session id.
runner = InMemoryRunner(agent=root_agent, app_name=APP_NAME)
_sessions: dict[str, str] = {}


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    reply: str
    session_id: str
    # Optional pipeline evidence — populated only when the TRACE_RESPONSE env
    # var is set. Not model chain-of-thought; just serialized pipeline data.
    # Groundwork for a future UI panel; None (and omitted) when tracing is off.
    trace: Optional[dict] = None


TRACE_RESPONSE = bool(os.getenv("TRACE_RESPONSE"))


async def _get_or_create_session(session_id: Optional[str]) -> tuple[str, str]:
    if session_id and session_id in _sessions:
        return session_id, _sessions[session_id]
    new_sid = session_id or str(uuid.uuid4())
    session = await runner.session_service.create_session(
        app_name=APP_NAME,
        user_id=new_sid,
    )
    _sessions[new_sid] = session.id
    return new_sid, session.id


async def _run_turn(
    session_id: str,
    adk_session_id: str,
    message: types.Content,
    state_delta: Optional[dict] = None,
) -> tuple[str, dict]:
    """Runs one turn against root_agent and collects the agent's reply text.

    Returns (reply, run_meta). run_meta records which tool the model selected
    and whether the reply was Python-templated or model-formatted — used for
    the optional trace; it is cheap to collect and ignored when tracing off.
    """
    reply_parts: list[str] = []
    run_meta: dict = {"tool_selected": None, "response_stage": "model-formatted"}
    async with Aclosing(
        runner.run_async(
            user_id=session_id,
            session_id=adk_session_id,
            new_message=message,
            state_delta=state_delta or None,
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
                        continue
                    # Python-templated reply: a "template" tool set
                    # skip_summarization, so the final event is a
                    # function_response carrying display_response instead of a
                    # model-generated text part.
                    fr = getattr(part, "function_response", None)
                    resp = getattr(fr, "response", None) if fr else None
                    if isinstance(resp, dict) and resp.get("display_response"):
                        reply_parts.append(resp["display_response"])
                        run_meta["response_stage"] = "python-templated"
    reply = repair_dispute_url_in_reply("".join(reply_parts).strip())
    return reply, run_meta


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    session_id, adk_session_id = await _get_or_create_session(req.session_id)
    message = types.Content(role="user", parts=[types.Part(text=req.message)])

    t = time.perf_counter()
    run_meta: dict = {}
    state_delta: dict = {}
    short_circuited = False
    try:
        # Deterministic pre-pipeline runs first, in plain Python — no model
        # call. It only reaches the model at all when status == "ready".
        short_circuit_reply, state_delta = await run_pre_pipeline_turn(
            runner.session_service,
            APP_NAME,
            session_id,
            adk_session_id,
            query=req.message,
            message=message,
        )
        state_delta = state_delta or {}
        if short_circuit_reply is not None:
            reply = short_circuit_reply
            short_circuited = True
        else:
            reply, run_meta = await _run_turn(
                session_id, adk_session_id, message, state_delta=state_delta
            )
    except APIError:
        log.exception("Gemini API error during /chat turn")
        reply = FRIENDLY_BUSY_MESSAGE
    except Exception as e:
        log.exception("Unexpected error during /chat turn")
        reply = f"Something went wrong handling that ({e.__class__.__name__}). Please try again."
    else:
        log.info(f"[timing] total turn: {time.perf_counter() - t:.3f}s")
        log_production_traffic(
            query=req.message,
            intent_tier=state_delta.get("last_intent_tier"),
            final_intent=state_delta.get("last_detected_intent"),
            final_tool_called=None if short_circuited else run_meta.get("tool_selected"),
        )

    trace = None
    if TRACE_RESPONSE:
        trace = await _build_trace(adk_session_id, session_id, run_meta,
                                   short_circuited, round((time.perf_counter() - t) * 1000, 1))

    return ChatResponse(
        reply=reply or "Please try again.", session_id=session_id, trace=trace
    )


async def _build_trace(adk_session_id: str, session_id: str, run_meta: dict,
                       short_circuited: bool, total_ms: float) -> dict:
    """Assemble the optional evidence trace from data the pipeline already
    computed (state['pipeline_trace']) plus the tool the model selected this
    turn. Never raises into the response path."""
    try:
        session = await runner.session_service.get_session(
            app_name=APP_NAME, user_id=session_id, session_id=adk_session_id,
        )
        pipeline_trace = dict((session.state or {}).get("pipeline_trace") or {})
    except Exception:
        log.exception("Failed to read pipeline_trace for trace response")
        pipeline_trace = {}

    if short_circuited:
        # No model call at all — pre-pipeline answered directly.
        pipeline_trace["response_stage"] = "pipeline-short-circuit"
        pipeline_trace.setdefault("tool_selected", None)
    else:
        pipeline_trace["tool_selected"] = run_meta.get("tool_selected")
        # The pipeline pre-labels response_stage as "python-templated"; a
        # model-formatted turn (e.g. out-of-scope, or a future model path)
        # overrides it here with what actually happened.
        if run_meta.get("response_stage"):
            pipeline_trace["response_stage"] = run_meta["response_stage"]

    pipeline_trace.setdefault("timings_ms", {})["total_turn"] = total_ms
    return pipeline_trace


@app.on_event("startup")
async def _startup_warmup():
    # Build all retrieval/extraction indexes once, before serving traffic, so
    # the first concurrent requests never race a cold lazy build (P1).
    from rag.warmup import warm_indexes
    warm_indexes()


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.on_event("shutdown")
async def shutdown():
    await runner.close()


# Serve the frontend (index.html + /assets/hdfc_logo.png)
app.mount("/static", StaticFiles(directory="frontend"), name="static")


@app.get("/")
async def index():
    return FileResponse("frontend/index.html")
