"""
remote/qwen_server.py -- FastAPI server for the fine-tuned Qwen2.5-3B
checkpoint (base model + LoRA adapter), meant to run ON a rented GPU
instance (Vast.ai), not on this project's local machine.

This is the same model-loading logic as agents/backends/qwen_llm.py's old
in-process _QwenEngine class (identical BitsAndBytesConfig -- 4-bit, nf4,
double-quant -- identical device_map={"": 0}, identical explicit
eos_token_id=[151645, 151643] fix), wrapped in one HTTP endpoint instead
of an in-process singleton. See DECISIONS.md for why serving moved off
the local machine (6GB GPU could not reliably hold both Qwen and this
project's embedding/extraction models at once, and per-call latency was
poor even alone).

Two deliberate differences from the old local _QwenEngine:
  1. EAGER load at startup, not lazy-on-first-request. A rented GPU
     instance bills per hour regardless of usage, so there's no cost
     reason to defer the ~1-2min load to the first real request and every
     reason to want that cost paid once, predictably, at boot.
  2. API-key gated. This process listens on a port Vast.ai maps to the
     public internet -- unlike the old local adapter, which only ever
     received traffic from this same machine's loopback interface.

The adapter ships with this repo (data/models/checkpoint-1008, via
git-lfs) -- default ADAPTER_PATH below assumes this script is run from
the repo root on the remote instance (see remote/setup_commands.sh for
the clone + git-lfs pull). Override QWEN_ADAPTER_PATH if you're running
this from a different layout.

Run (on the remote instance, after `git lfs pull` -- see
remote/setup_commands.sh):
    QWEN_API_KEY=<key> uvicorn remote.qwen_server:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, Header, HTTPException
from peft import PeftModel
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE_MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
ADAPTER_PATH = Path(os.getenv("QWEN_ADAPTER_PATH", "./data/models/checkpoint-1008"))

API_KEY = os.getenv("QWEN_API_KEY")
if not API_KEY:
    raise RuntimeError(
        "QWEN_API_KEY is not set. This server is reachable from the public "
        "internet once Vast.ai maps its port -- refusing to start unguarded."
    )

app = FastAPI()

# Populated once by load_model() at startup. A plain dict (not a class
# singleton like the old _QwenEngine) since there is now exactly one
# engine per process by construction -- FastAPI's startup event already
# guarantees the "load once" property the old lazy-singleton pattern was
# providing locally.
_engine: dict[str, Any] = {}


class GenerateRequest(BaseModel):
    messages: list[dict[str, Any]]
    # Raised from 300 -- live testing showed multi-merchant/multi-clause
    # tool calls getting truncated at 300. Safe with eos_token_id fixed
    # (see the explicit eos_token_id= below): a correctly-terminating
    # response stops well short of this regardless.
    max_new_tokens: int = 500


class GenerateResponse(BaseModel):
    text: str


@app.on_event("startup")
def load_model() -> None:
    print(f"Loading {BASE_MODEL_NAME} (4-bit) + adapter {ADAPTER_PATH} ...", flush=True)

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        quantization_config=quant_config,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base_model, str(ADAPTER_PATH))
    model.eval()

    _engine["tokenizer"] = tokenizer
    _engine["model"] = model
    print(f"Qwen engine ready (device={model.device}).", flush=True)


def _check_api_key(x_api_key: str | None) -> None:
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


@app.get("/health")
def health() -> dict[str, Any]:
    # Deliberately unauthenticated -- a liveness/load-progress probe, not a
    # data-bearing endpoint, so there's nothing here worth gating behind
    # the API key. Lets the setup script's health-check curl stay simple.
    return {"status": "ok", "model_loaded": "model" in _engine}


@app.post("/generate", response_model=GenerateResponse)
def generate(
    req: GenerateRequest, x_api_key: str | None = Header(default=None, alias="X-API-Key")
) -> GenerateResponse:
    _check_api_key(x_api_key)
    if "model" not in _engine:
        raise HTTPException(status_code=503, detail="Model still loading, try again shortly.")

    tokenizer = _engine["tokenizer"]
    model = _engine["model"]

    prompt_text = tokenizer.apply_chat_template(
        req.messages, tokenize=False, add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=req.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            # Explicit, not inherited from model.generation_config -- see
            # agents/backends/qwen_llm.py's generate() call for the full
            # rationale (checked, on the local setup, that this wasn't
            # strictly required for correct config resolution, but it's a
            # zero-cost guarantee against any transformers/peft version
            # skew on whatever image this ends up running on).
            eos_token_id=[151645, 151643],
        )
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return GenerateResponse(text=text)
