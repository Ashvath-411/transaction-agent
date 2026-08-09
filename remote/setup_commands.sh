#!/usr/bin/env bash
# remote/setup_commands.sh
#
# Reference commands for setting up the Qwen serving instance on a rented
# Vast.ai GPU box (RTX 4070 Ti / 4060 Ti, PyTorch/CUDA template). NOT meant
# to be scp'd and run unattended -- paste each numbered block into the
# SSH/web-terminal session in order, and read the comments as you go.
# Assumes a PyTorch/CUDA base image (torch + CUDA already installed).
#
# What you'll walk away with: QWEN_REMOTE_API_KEY (printed in step 4) and
# QWEN_REMOTE_URL (the instance's public IP + Vast's mapped external port
# for container port 8000, from the Vast.ai dashboard) -- both go into
# this project's local .env once you're done.

# ── 1. Sanity check the box actually has what this needs ────────────────
python3 -c "import torch; print('cuda available:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# ── 2. Install the deps the base image doesn't already have ─────────────
# Pinned to the exact same versions this project's local requirements.txt
# uses, deliberately -- avoids introducing a NEW transformers/peft version
# skew on top of the one already investigated locally (see DECISIONS.md's
# qwen-serving-timeout entry). torch/CUDA are assumed already present in
# the base image; this only adds what generate_content_async's remote
# call path needs.
pip install --no-cache-dir \
  transformers==5.12.1 \
  peft==0.20.0 \
  accelerate==1.14.0 \
  bitsandbytes==0.50.0 \
  fastapi==0.138.1 \
  "uvicorn[standard]==0.49.0"

# Confirm bitsandbytes actually found a usable CUDA build (a common
# failure point on unfamiliar images -- fails loud and fast here, not
# 90 seconds into a model load later):
python3 -c "import bitsandbytes; print('bitsandbytes OK:', bitsandbytes.__version__)"

# ── 3. Download ONLY the fine-tuned adapter directory, not the full repo ─
# The adapter ships IN this repo already (data/models/checkpoint-1008, via
# git-lfs) -- no separate download source, no training, nothing to
# provide yourself. Install git-lfs on this box first (git-lfs.com), then
# a shallow + blob-filtered + sparse clone pulls just
# data/models/checkpoint-1008 and its real LFS content, not the rest of
# the repo/history. Much smaller/faster than a normal clone.
cd ~
git lfs install
git clone --no-checkout --depth 1 --filter=blob:none \
  https://github.com/Ashvath-411/hdfc_slm_agent.git
cd hdfc_slm_agent
git sparse-checkout init --cone
git sparse-checkout set data/models/checkpoint-1008
git checkout
git lfs pull --include="data/models/checkpoint-1008/*"

# Sanity check -- adapter_model.safetensors should be tens of MB, NOT a
# few hundred bytes (a few hundred bytes means git-lfs pull didn't run
# and this is still the raw LFS pointer file, not the real weights):
ls -la ~/hdfc_slm_agent/data/models/checkpoint-1008/adapter_model.safetensors

# ── 4. Write the server script and pick an API key ───────────────────────
# This embeds remote/qwen_server.py's exact contents (from this repo, as
# reviewed locally) -- paste this whole block as one unit, the heredoc
# depends on it being unbroken.
mkdir -p ~/qwen_server && cd ~/qwen_server
cat > qwen_server.py << 'PYEOF'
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

Run (on the remote instance, after the adapter has been git-lfs-pulled --
see remote/setup_commands.sh):
    QWEN_API_KEY=<key> uvicorn qwen_server:app --host 0.0.0.0 --port 8000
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
ADAPTER_PATH = Path(os.getenv("QWEN_ADAPTER_PATH", "~/hdfc_slm_agent/data/models/checkpoint-1008")).expanduser()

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
PYEOF

# ── 5. Start the server, backgrounded so it survives SSH disconnecting ──
export QWEN_API_KEY=$(python3 -c "import secrets; print(secrets.token_hex(32))")
echo "=================================================================="
echo "QWEN_REMOTE_API_KEY=$QWEN_API_KEY"
echo "Copy this into the local .env NOW -- it is not saved anywhere else."
echo "=================================================================="
export QWEN_ADAPTER_PATH=~/hdfc_slm_agent/data/models/checkpoint-1008

nohup uvicorn qwen_server:app --host 0.0.0.0 --port 8000 \
  > ~/qwen_server.log 2>&1 &
disown
echo "Server starting in background (pid $!). Logs: ~/qwen_server.log"

# ── 6. Confirm it's actually up ──────────────────────────────────────────
# Model load takes ~1-2 min (same cost the old local setup paid on first
# request; here it happens once, at startup). Poll until model_loaded:true:
for i in $(seq 1 40); do
  resp=$(curl -s http://localhost:8000/health)
  echo "[$i] $resp"
  echo "$resp" | grep -q '"model_loaded":true' && break
  sleep 5
done

# Full round-trip smoke test, still from inside the box (loopback):
curl -s -X POST http://localhost:8000/generate \
  -H "X-API-Key: $QWEN_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Reply with exactly: ok"}], "max_new_tokens": 20}'

# ── 7. From your LOCAL machine, once you have the public IP:port ─────────
# Get these from the Vast.ai instance dashboard -- NOT port 8000 itself,
# Vast maps container ports to a different external port per instance.
#   curl -s http://<public-ip>:<mapped-port>/health
#   curl -s -X POST http://<public-ip>:<mapped-port>/generate \
#     -H "X-API-Key: <the key printed in step 5>" \
#     -H "Content-Type: application/json" \
#     -d '{"messages": [{"role": "user", "content": "Reply with exactly: ok"}], "max_new_tokens": 20}'
#
# Once that works, fill QWEN_REMOTE_URL=http://<public-ip>:<mapped-port>
# and QWEN_REMOTE_API_KEY=<the key> into this project's local .env.
