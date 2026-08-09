"""
Custom google.adk BaseLlm adapter for the fine-tuned Qwen2.5-3B checkpoint
(checkpoint-1008 / data/models/checkpoint-1008, a LoRA adapter, shipped
with this repo via git-lfs). Mirrors
sarvam_llm.py's pattern -- NOT generic LiteLlm, NOT a raw OpenAI-compatible
client -- for the same injection-safety reason documented there: a generic
OpenAI-compatible path can surface a model's raw reasoning/prose as visible
response text, which under prompt injection leaks tool/schema names to the
customer. This adapter only ever emits EITHER a parsed function_call OR raw
text (never both), and never trusts its own judgement about whether a
text-only response is legitimate -- agents/agent.py's
pipeline_authority_callback safety net is what actually enforces "a
tool-expecting turn that got no function_call is replaced with a generic
apology", backend-agnostically. See _raw_text_to_llm_response's docstring
for the exact contract.

===============================================================================
DECISION 1 -- serving path: QWEN_MODE picks remote HTTP or local in-process
===============================================================================
Two supported serving paths, chosen by QWEN_MODE (env: "local" | "remote",
default "remote"):

  - "remote" (the original Vast.ai path): calls a rented GPU instance
    running remote/qwen_server.py over HTTP (_QwenRemoteClient below).
    Nothing on this machine needs torch/transformers/peft/bitsandbytes for
    this path -- just httpx. Needs QWEN_REMOTE_URL / QWEN_REMOTE_API_KEY.
  - "local": loads the base model + LoRA adapter directly via HF
    transformers + peft, in-process, on THIS machine (_QwenLocalEngine
    below). USE_CUDA (env: "true" | "false", default "false") picks
    4-bit-quantized GPU inference (needs an NVIDIA GPU + bitsandbytes) or
    plain CPU inference (works anywhere, no extra deps beyond
    torch/transformers/peft, just slow -- a few tokens/sec).

This adapter previously supported ONLY local in-process serving, then
ONLY remote (Vast.ai) serving after this machine's 6GB GPU proved unable
to reliably hold Qwen (4-bit, ~2GB) alongside this project's own
embedding/extraction models without VRAM contention (see DECISIONS.md's
OOM entry), and its ~2 tok/s decode speed made real end-to-end testing
impractically slow (see DECISIONS.md's qwen-serving-timeout entry). Local
mode is back as an explicit opt-in for anyone who DOES have a capable
GPU (or is fine with slow CPU inference for testing) and doesn't want to
rent/manage a remote instance -- the remote path remains the recommended
one for real usage. Local mode's model-loading logic mirrors
remote/qwen_server.py exactly (same BitsAndBytesConfig when USE_CUDA=true,
same device_map, same eos_token_id fix).

===============================================================================
DECISION 2 -- tool-calling format: inline JSON, not native chat-template
  <tool_call> tags
===============================================================================
checkpoint-1008's own chat_template.jinja implements Hermes-style native
tool-calling (a "tools" list triggers a <tools> block + instructs the model
to answer inside <tool_call></tool_call> XML tags). checkpoint-1008 was
NEVER trained against that rendering path, though: inspecting
scripts/build_sft_format.py (which produced the exact chat-message rows
scripts/train_lora_h100.py trained on) shows every training example's
"tools" key absent entirely, and every assistant target is a BARE JSON
object as the whole message content -- either {"tool": ..., "args": {...}}
(tool-selection turns) or a flat filter object (pure-extraction turns).
Passing `tools=` through apply_chat_template here would invoke a rendering
convention the LoRA delta was never trained against, so this adapter
deliberately does NOT do that. Tool schemas are still included in the
prompt (matching the task brief's "tool schemas, always, same as today"),
just as a plain-text JSON block appended to the system message rather than
through the native mechanism -- consistent with what the model actually
learned from, while still giving it the schema grounding RULE 5 (in
prompts/qwen/base_prompt.txt) references.

===============================================================================
DECISION 3 -- Qwen's "explicit null for every unset param" quirk
===============================================================================
Normalized in THIS adapter (see _raw_text_to_llm_response): every key whose
value is null is stripped from the parsed tool-call args uniformly, before
the function_call Part is ever constructed. Chosen over leaving it to the
downstream validation gate because prompts/qwen/base_prompt.txt's RULE 2
requires an unresolved field to be omitted entirely, not present-with-null
-- stripping here enforces that uniformly for every field, without needing
this adapter (or the validation gate) to know which fields were actually
listed in STILL MISSING this turn. tools/enrich_transactions.py already had
a narrower, field-specific version of this same fix (sort_by/sort_order
only, from an earlier observation of this exact quirk); this generalizes it
at the source instead of requiring every tool to special-case it.

===============================================================================
DECISION 4 -- JSON-shaped-but-wrong-schema output is a failure, not text
===============================================================================
Live testing surfaced a real incident: on a turn where the model should
have emitted {"tool": ..., "args": {...}}, it instead emitted
{"name": ..., "arguments": {...}} -- the native Hermes tool-call key names
(see Decision 2) instead of the trained ones. Before this fix,
_extract_first_json_object found a dict, tool_name/args came back None
(wrong keys), and the code fell through to treating the raw JSON text as
legitimate plain-text content -- which then reached the customer verbatim,
leaking the model's internal tool-call attempt. Fixed by treating "found
SOME JSON object, but not in the {tool, args} shape" as a generation
failure (an error LlmResponse), not as text. Plain-text passthrough now
only happens when NO JSON object is found at all, which is the actual
signal of genuine natural-language output (e.g. a real confirmation-only
reply). See DECISIONS.md for the incident this fixes.

===============================================================================
DECISION 5 -- recover the native {"name", "arguments"} shape instead of
  only rejecting it; suppress tool schemas + reject tool-call-shaped
  output on confirmation-only turns
===============================================================================
Two more live-confirmed incidents, both fixed together:

(a) The model sometimes wraps its whole response in <tool_call>...
</tool_call> tags (Decision 2's native format bleeding through despite
never being trained on it) AND uses {"name": ..., "arguments": ...}
where `arguments` is itself a JSON-ENCODED STRING, not a nested object.
Decision 4 correctly stops this from leaking to the customer, but simply
rejecting it throws away a recoverable, unambiguous tool-call attempt.
_extract_first_json_object now strips a <tool_call> wrapper before
parsing, and _normalize_tool_call_obj recognizes {name, arguments} as an
alternate shape, json.loads()-ing `arguments` if it's a string. Only
truly ambiguous/malformed output still becomes QWEN_MALFORMED_TOOL_CALL.

(b) Confirmation-only turns (prompts/qwen/confirmation_only_module.txt)
kept getting a tool-call attempt anyway. Two contributing causes, both
addressed: the tool-schema block was being appended to EVERY turn
unconditionally, priming tool-calling behavior regardless of what the
text instructions said -- now suppressed on confirmation-only turns. And
as a safety net independent of whether that helps: a tool-call-shaped
response on a turn known to be confirmation-only is now always treated
as a failure (QWEN_CONFIRMATION_TURN_TOOL_CALL), never silently accepted
as a real tool call, regardless of how well-formed it looks.

===============================================================================
DECISION 6 -- confirmation-only detection: a request-scoped ContextVar,
  NOT a string match against the composed prompt
===============================================================================
Decision 5(b)'s first cut detected "is this turn confirmation-only" by
checking whether CONFIRMATION_ONLY_MARKER ("CONFIRMATION-ONLY TURN")
appeared in the composed system_instruction. This was WRONG and caused a
live incident: base_prompt.txt's own RULE 0 text and its "CONFIRMATION-
ONLY TURNS" section -- both present on EVERY turn, not just confirmation-
only ones -- contain that exact substring ("CONFIRMATION-ONLY TURNS"
contains "CONFIRMATION-ONLY TURN"). The marker matched unconditionally on
every single turn, meaning tool schemas were being suppressed and
well-formed tool calls were being rejected as QWEN_CONFIRMATION_TURN_
TOOL_CALL on ordinary queries -- confirmed live via three failing normal
queries all showing confirmation_only_module: False in the prompt trace
(the trace was correct) while the marker check (independently wrong)
fired anyway. Root-caused by composing a normal-turn prompt and checking
`CONFIRMATION_ONLY_MARKER in prompt` directly -- True every time,
regardless of is_confirmation_only.

Fixed by removing string-matching from this decision entirely.
agents/agent.py's get_instruction callback already computes the correct,
trustworthy boolean (agents/qwen_prompt.py's compose_qwen_prompt returns
it as trace["confirmation_only_module"]) -- that SAME callback now sets
_confirmation_only_turn (a contextvars.ContextVar, defined below) right
before returning, and generate_content_async reads it instead of
re-deriving anything from prompt text. This is reliable because ADK's
LlmAgent resolves the instruction callback and then calls
model.generate_content_async(...) within the same request-handling
asyncio task -- contextvars propagate correctly within one task's call
chain, and each incoming turn gets its own task (concurrent turns don't
share context), unlike the single shared QwenLlm/_model instance, which
made a plain instance attribute unsafe here. Default is False (fail
toward "normal turn") if the var is ever read before being set, which is
the safe direction: worst case a genuine confirmation-only turn is missed
by this specific check, not that every normal turn gets rejected.

===============================================================================
DECISION 7 -- confirmation-only turns skip the model entirely; deterministic
  keyword matching instead, zero remote calls
===============================================================================
Decisions 4-6 were an escalating series of prompt/parsing mitigations for
this exact turn type (suppress tool schemas, reject tool-call-shaped output,
fix false-positive detection) -- checkpoint-1008 still failed it, 5 times in
a row across multiple prompt variants and output formats, after all of that.
A yes/no interpretation does not need an LLM at all, and this whole pipeline
is already deterministic-first everywhere else it can be (RAG intent tier,
parameter extraction, transaction narrowing -- see agents/pipeline.py) --
this closes the one remaining turn type that wasn't, instead of attempting a
sixth prompt-engineering fix on a turn type with a five-strike track record.

agents/agent.py's get_instruction callback now also sets
deterministic_confirmation_reply (a second ContextVar, same request-scoped
mechanism as Decision 6, defined below) whenever confirmation_only_turn is
True -- the exact customer-facing reply text, already decided by
agents/qwen_prompt.py's classify_confirmation_reply (fixed keyword sets:
yes/yeah/yep/sure/correct/right -> confirm; no/nah/nope/wrong/"not me" ->
deny; anything else -> a direct "please answer yes or no" re-ask) and
compose_confirmation_reply (renders the actual reply, using dispute_context
for the merchant/amount/date/dispute-url this adapter has no access to
itself). generate_content_async checks this FIRST, before building messages
or touching _QwenRemoteClient at all -- when set, it yields that text
directly as the turn's LlmResponse and returns, never calling the remote
Qwen server. This is scoped to Qwen specifically: Sarvam has not shown this
failure mode (verified live -- see DECISIONS.md's 2026-08-06 entry) and its
existing model-routed Step 3 handles replies this fixed keyword list
deliberately doesn't (e.g. "wrong merchant, it's actually X") -- that
working behavior is untouched.

None (the default) is the safe fallback direction here too: if
qwen_prompt.py ever fails to derive a reply (or this isn't a
confirmation-only turn at all), this stays unset and generate_content_async
falls through to the normal remote-call path exactly as before -- the
deterministic path only ever ADDS a short-circuit, it never removes the
existing fallback machinery Decisions 4-6 built.
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, AsyncGenerator

import httpx
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from agents.backends.sarvam_llm import _messages_from_contents, _tools_from_request

log = logging.getLogger(__name__)

# Set by agents/agent.py's get_instruction callback, immediately after it
# computes compose_qwen_prompt's trace["confirmation_only_module"] -- the
# one place that boolean is actually known correctly. Read by
# generate_content_async below. See Decision 6 for why this replaced a
# string-match check that had a live false-positive incident. Reliable
# because both the set and the get happen within the same request's
# asyncio task (ADK resolves the instruction, then calls the model, in one
# call chain per turn); default False is the safe direction if ever read
# unset.
confirmation_only_turn: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "qwen_confirmation_only_turn", default=False,
)

# Set alongside confirmation_only_turn, same request-scoped-ContextVar
# mechanism and same reasoning (Decision 6) -- carries the ALREADY-DECIDED
# customer-facing reply text for a confirmation-only turn (keyword-matched
# from the raw customer reply by agents/qwen_prompt.py's
# classify_confirmation_reply/compose_confirmation_reply, which has access to
# pipeline state this adapter does not). See Decision 7 below: when this is
# set, generate_content_async returns it directly and never calls the remote
# Qwen server at all for that turn -- not "call Qwen with a better prompt",
# an actual zero-model-call short circuit. None (the default) means either
# this isn't a confirmation-only turn, or the caller hit an error deriving a
# reply -- either way, None means "fall back to calling the model", the safe
# direction.
deterministic_confirmation_reply: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "qwen_deterministic_confirmation_reply", default=None,
)

# See Decision 1: "local" loads the model in-process on this machine,
# "remote" (default) calls a rented HTTP server. Anything other than
# "local" is treated as remote -- the safe default, since local mode has a
# real prerequisite (the adapter on disk, see ADAPTER_PATH below) that a
# plain typo in this var shouldn't silently trigger.
QWEN_MODE = os.getenv("QWEN_MODE", "remote").lower()
# Only consulted when QWEN_MODE=local. true -> 4-bit-quantized GPU
# inference (needs an NVIDIA GPU + bitsandbytes); false (default) -> plain
# CPU inference, no GPU or bitsandbytes needed, works on any machine
# (Windows/Mac/Linux) but slow.
USE_CUDA = os.getenv("USE_CUDA", "false").strip().lower() == "true"

# Fixed code constants, not env vars (there's exactly one right value for
# each on this project, and an env var here would just be one more way to
# misconfigure it) -- see Decision 1. ADAPTER_PATH is repo-root-relative
# (resolved from this file's own location via pathlib, not a hardcoded
# absolute path) so it works identically on Windows/Mac/Linux and
# regardless of the current working directory the process was started
# from. Matches data/models/checkpoint-1008 -- the fine-tuned adapter
# actually SHIPPED in this repo via git-lfs (see .gitattributes); no
# training or separate download needed to use QWEN_MODE=local.
BASE_MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
ADAPTER_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "models" / "checkpoint-1008"

# Filled in once the Vast.ai instance is rented -- see remote/setup_commands.sh
# step 7. Left blank (not a placeholder string like "TODO") so a misconfigured
# deployment fails loudly at first use instead of trying to connect to a
# literal "TODO" host. Only relevant when QWEN_MODE=remote.
QWEN_REMOTE_URL = os.getenv("QWEN_REMOTE_URL", "").rstrip("/")
QWEN_REMOTE_API_KEY = os.getenv("QWEN_REMOTE_API_KEY", "")
QWEN_REMOTE_TIMEOUT_S = float(os.getenv("QWEN_REMOTE_TIMEOUT_S", "120"))


def _render_tool_schemas_text(tools: list[dict[str, Any]] | None) -> str:
    """Plain-text JSON tool-schema block -- see module docstring, Decision 2,
    for why this is NOT passed through apply_chat_template's native
    `tools=` mechanism."""
    if not tools:
        return ""
    lines = [
        "===============================================================================",
        "AVAILABLE TOOLS",
        "===============================================================================",
        'Call exactly one of these tools by returning ONLY a JSON object of the exact '
        'shape {"tool": "<name>", "args": {<arguments>}} as your entire response -- no '
        "other text, no markdown, nothing before or after it.",
        "",
    ]
    for entry in tools:
        fn = entry.get("function", entry)
        lines.append(f"### {fn.get('name')}")
        if fn.get("description"):
            lines.append(fn["description"])
        lines.append(json.dumps(fn.get("parameters", {}), indent=2))
        lines.append("")
    return "\n".join(lines).strip()


_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)


def _extract_first_json_object(text: str) -> dict[str, Any] | None:
    """Best-effort JSON-object extraction from raw model output.

    Strips a <tool_call>...</tool_call> wrapper first if present (Decision
    5(a) -- the native chat-template format bleeding through despite never
    being trained on it). Then tries the whole stripped text (the common,
    well-behaved case -- checkpoint-1008 was trained to emit nothing but
    the JSON object, so this succeeds most of the time and the
    brace-matching fallback below never runs). Falls back to scanning for
    the first balanced `{...}` substring, so a small amount of wrapping
    prose (a "malformed JSON"-adjacent but recoverable failure mode)
    doesn't automatically count as total omission. Returns None -- never
    raises -- when nothing parseable is found; the caller treats that as
    "no tool call", which is the correct, safe default for both a genuine
    confirmation-only turn and a genuine failure.
    """
    tag_match = _TOOL_CALL_TAG_RE.search(text)
    if tag_match:
        text = tag_match.group(1)

    stripped = text.strip()
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start:i + 1]
                    try:
                        obj = json.loads(candidate)
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    break
        start = text.find("{", start + 1)
    return None


def _normalize_tool_call_obj(obj: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
    """Recognize both the trained {"tool", "args"} shape and the native
    Hermes {"name", "arguments"} shape (Decision 5(a)), recovering the
    latter -- including when `arguments` is itself a JSON-encoded string
    rather than a nested object -- instead of only rejecting it. Returns
    (None, None) when neither shape matches, which the caller treats as a
    genuine malformed/failed tool call."""
    tool_name = obj.get("tool")
    args = obj.get("args")
    if isinstance(tool_name, str) and tool_name and isinstance(args, dict):
        return tool_name, args

    name = obj.get("name")
    arguments = obj.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = None
    if isinstance(name, str) and name and isinstance(arguments, dict):
        return name, arguments

    return None, None


class _QwenRemoteClient:
    """Thin async HTTP client for remote/qwen_server.py, running on a
    rented Vast.ai GPU instance. Replaces the old in-process _QwenEngine
    (see module docstring, Decision 1) -- same call shape
    (`generate(messages, max_new_tokens)` -> raw text), so QwenLlm's
    parsing/safety logic below needed no changes beyond how that text is
    obtained."""

    _client: "httpx.AsyncClient | None" = None

    @classmethod
    def client(cls) -> "httpx.AsyncClient":
        if cls._client is None:
            if not QWEN_REMOTE_URL:
                raise RuntimeError(
                    "QWEN_REMOTE_URL is not set. Rent the Vast.ai instance, run "
                    "remote/setup_commands.sh on it, then set QWEN_REMOTE_URL "
                    "(and QWEN_REMOTE_API_KEY) in .env."
                )
            cls._client = httpx.AsyncClient(
                base_url=QWEN_REMOTE_URL,
                headers={"X-API-Key": QWEN_REMOTE_API_KEY},
                timeout=QWEN_REMOTE_TIMEOUT_S,
            )
        return cls._client

    @classmethod
    async def generate(cls, messages: list[dict[str, Any]], max_new_tokens: int) -> str:
        response = await cls.client().post(
            "/generate", json={"messages": messages, "max_new_tokens": max_new_tokens},
        )
        response.raise_for_status()
        return response.json()["text"]

    @classmethod
    def generate_sync(cls, messages: list[dict[str, Any]], max_new_tokens: int) -> str:
        """Sync counterpart of generate() for callers outside the ADK async
        path (extractors/parameter_extractor.py's _generate_json_text).
        Deliberately a separate httpx.Client call, not asyncio.run(generate())
        -- that would fail/deadlock if called from within an already-running
        event loop, which the async ADK call path sometimes is."""
        if not QWEN_REMOTE_URL:
            raise RuntimeError(
                "QWEN_REMOTE_URL is not set. Rent the Vast.ai instance, run "
                "remote/setup_commands.sh on it, then set QWEN_REMOTE_URL "
                "(and QWEN_REMOTE_API_KEY) in .env -- or set QWEN_MODE=local "
                "to run in-process instead."
            )
        response = httpx.post(
            f"{QWEN_REMOTE_URL}/generate",
            json={"messages": messages, "max_new_tokens": max_new_tokens},
            headers={"X-API-Key": QWEN_REMOTE_API_KEY},
            timeout=QWEN_REMOTE_TIMEOUT_S,
        )
        response.raise_for_status()
        return response.json()["text"]


class _QwenLocalEngine:
    """Lazy-loaded in-process base model + LoRA adapter (QWEN_MODE=local).
    Mirrors remote/qwen_server.py's load_model()/generate() exactly for the
    USE_CUDA=true path (identical BitsAndBytesConfig, device_map,
    eos_token_id fix); adds a USE_CUDA=false plain-CPU path that
    remote/qwen_server.py doesn't need (it always runs on a rented GPU).
    A module-level singleton (class attributes, not an instance) since
    there is exactly one local engine per process -- same reasoning as
    remote/qwen_server.py's `_engine` dict."""

    _model: Any = None
    _tokenizer: Any = None

    @classmethod
    def _load(cls) -> None:
        if cls._model is not None:
            return

        if not ADAPTER_PATH.exists():
            raise RuntimeError(
                f"QWEN_MODE=local expects the fine-tuned LoRA adapter shipped "
                f"with this repo at {ADAPTER_PATH}, which doesn't exist on "
                f"disk. This usually means the repo was cloned without "
                f"git-lfs -- run `git lfs install && git lfs pull` from the "
                f"repo root, then retry. See README.md's Quick Start."
            )

        weights_file = ADAPTER_PATH / "adapter_model.safetensors"
        # A real adapter weights file is tens of MB+; a few hundred bytes
        # means git-lfs never smudged the actual content and this is still
        # the raw LFS pointer text file (`version https://git-lfs...`) --
        # a much more confusing failure if left to surface later as a
        # safetensors parse error instead of caught here with a clear fix.
        if weights_file.exists() and weights_file.stat().st_size < 1_000_000:
            raise RuntimeError(
                f"{weights_file} exists but is only "
                f"{weights_file.stat().st_size} bytes -- that's a git-lfs "
                f"pointer file, not the real adapter weights. Run "
                f"`git lfs install && git lfs pull` from the repo root, "
                f"then retry."
            )

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        log.info("qwen_local_load_start: base=%s adapter=%s use_cuda=%s",
                  BASE_MODEL_NAME, ADAPTER_PATH, USE_CUDA)

        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)

        if USE_CUDA:
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "USE_CUDA=true but torch.cuda.is_available() is False -- "
                    "no NVIDIA GPU visible to torch on this machine. Set "
                    "USE_CUDA=false for CPU-only local inference (slower, "
                    "works anywhere) or QWEN_MODE=remote for a hosted GPU."
                )
            # bitsandbytes is only ever imported on this branch -- see
            # requirements.txt, it's an optional/CUDA-only dependency, not
            # installed by default.
            from transformers import BitsAndBytesConfig
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            base_model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_NAME,
                quantization_config=quant_config,
                device_map={"": 0},
                low_cpu_mem_usage=True,
            )
        else:
            # bfloat16, not float32: halves the memory footprint (~6GB vs
            # ~12GB of weights for a 3B model) so this fits on a typical
            # 16GB laptop alongside everything else already running --
            # float32's extra precision buys nothing here since the
            # adapter itself was trained/evaluated at bf16 (see
            # scripts/train_lora_h100.py). torch's CPU kernels support
            # bf16 directly; no quantization library needed.
            base_model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL_NAME,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
            )

        model = PeftModel.from_pretrained(base_model, str(ADAPTER_PATH))
        model.eval()

        cls._tokenizer = tokenizer
        cls._model = model
        log.info("qwen_local_load_done: device=%s", model.device)

    @classmethod
    def generate_sync(cls, messages: list[dict[str, Any]], max_new_tokens: int) -> str:
        cls._load()
        import torch

        prompt_text = cls._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = cls._tokenizer(prompt_text, return_tensors="pt").to(cls._model.device)
        with torch.no_grad():
            output_ids = cls._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=cls._tokenizer.eos_token_id,
                # Same explicit fix as remote/qwen_server.py -- see that
                # file's generate() for the full rationale.
                eos_token_id=[151645, 151643],
            )
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        return cls._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


async def _generate(messages: list[dict[str, Any]], max_new_tokens: int) -> str:
    """Unified async entry point -- routes to local or remote serving based
    on QWEN_MODE. Local inference is CPU/GPU-bound blocking work, so it runs
    in a worker thread via asyncio.to_thread rather than blocking the event
    loop other turns/requests share."""
    if QWEN_MODE == "local":
        return await asyncio.to_thread(_QwenLocalEngine.generate_sync, messages, max_new_tokens)
    return await _QwenRemoteClient.generate(messages, max_new_tokens)


def generate_sync(messages: list[dict[str, Any]], max_new_tokens: int = 300) -> str:
    """Unified sync entry point for callers outside the ADK async path
    (extractors/parameter_extractor.py's _generate_json_text). Same
    QWEN_MODE routing as _generate above."""
    if QWEN_MODE == "local":
        return _QwenLocalEngine.generate_sync(messages, max_new_tokens)
    return _QwenRemoteClient.generate_sync(messages, max_new_tokens)


class QwenLlm(BaseLlm):
    """Minimal ADK BaseLlm adapter for the fine-tuned Qwen2.5-3B checkpoint.
    See module docstring for the four load-bearing design decisions."""

    model: str = "qwen2.5-3b-ft"
    # Safety cap against a runaway/repetition-loop generation on the remote
    # server, not a realistic per-call budget -- a tool-call JSON response
    # is normally well under 100 tokens. Raised from 300 -- live testing
    # showed multi-merchant/multi-clause tool calls (RULE 3's `clauses`
    # structure) getting truncated at 300. Safe to raise now that the
    # eos_token_id fix makes a correctly-terminating response stop well
    # short of the cap regardless -- this only raises the ceiling for the
    # genuinely long cases, it doesn't make every call slower.
    max_new_tokens: int = 500

    @classmethod
    def supported_models(cls) -> list[str]:
        return [r"qwen2\.5-3b.*"]

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        if stream:
            yield LlmResponse(
                error_code="QWEN_STREAM_UNSUPPORTED",
                error_message="Qwen streaming is not supported by this adapter.",
                model_version=self.model,
            )
            return

        # Decision 7: a confirmation-only turn with an already-decided
        # deterministic reply skips the remote model call entirely -- checked
        # first, before any message-building or HTTP-client work, so this is
        # a genuine zero-model-call short circuit, not just a smaller call.
        det_reply = deterministic_confirmation_reply.get()
        if confirmation_only_turn.get() and det_reply is not None:
            log.info(
                "qwen_confirmation_only_deterministic: resolved via keyword "
                "matching, remote Qwen server NOT called this turn"
            )
            yield LlmResponse(
                content=types.Content(role="model", parts=[types.Part.from_text(text=det_reply)]),
                model_version=self.model,
            )
            return

        self._maybe_append_user_content(llm_request)

        messages = _messages_from_contents(llm_request.contents)
        system_instruction = getattr(llm_request.config, "system_instruction", None)

        system_text = system_instruction or ""
        # Decision 6: read the ContextVar agents/agent.py's get_instruction
        # callback set for THIS turn, not a string match against the
        # prompt text (that approach had a live false-positive incident --
        # see Decision 6's full writeup). Suppressing the tool-schema
        # block unconditionally primed tool-calling behavior on
        # confirmation-only turns regardless of the plain-text instruction
        # not to -- suppressed here instead.
        is_confirmation_only = confirmation_only_turn.get()
        if not is_confirmation_only:
            tool_schema_text = _render_tool_schemas_text(_tools_from_request(llm_request))
            if tool_schema_text:
                system_text = (system_text + "\n\n" + tool_schema_text).strip()
        if system_text:
            messages = [{"role": "system", "content": system_text}] + messages

        try:
            raw_text = await _generate(messages, self.max_new_tokens)
        except httpx.TimeoutException as error:
            yield LlmResponse(
                error_code="QWEN_REMOTE_TIMEOUT",
                error_message=f"Remote Qwen server timed out after {QWEN_REMOTE_TIMEOUT_S}s: {error}",
                model_version=self.model,
            )
            return
        except httpx.HTTPStatusError as error:
            yield LlmResponse(
                error_code="QWEN_REMOTE_HTTP_ERROR",
                error_message=(
                    f"Remote Qwen server returned {error.response.status_code}: "
                    f"{error.response.text[:300]}"
                ),
                model_version=self.model,
            )
            return
        except httpx.HTTPError as error:
            yield LlmResponse(
                error_code="QWEN_REMOTE_CONNECTION_ERROR",
                error_message=f"{error.__class__.__name__}: {error}",
                model_version=self.model,
            )
            return
        except Exception as error:
            yield LlmResponse(
                error_code="QWEN_GENERATION_ERROR",
                error_message=f"{error.__class__.__name__}: {error}",
                model_version=self.model,
            )
            return

        yield self._raw_text_to_llm_response(raw_text, is_confirmation_only=is_confirmation_only)

    def _raw_text_to_llm_response(
        self, raw_text: str, is_confirmation_only: bool = False,
    ) -> LlmResponse:
        """Parse raw generated text into either a function_call Part or a
        plain-text Part -- never both, and never any prose alongside a
        parsed tool call (that would be exactly the reasoning/prose leak
        this adapter exists to prevent, see module docstring).

        A valid {"tool", "args"} object, or the recovered native
        {"name", "arguments"} shape (Decision 5(a)) -> function_call only,
        args' null-valued keys stripped (Decision 3) -- UNLESS this turn is
        known to be confirmation-only (Decision 5(b)), in which case a
        tool-call-shaped response is always a failure
        (QWEN_CONFIRMATION_TURN_TOOL_CALL), never accepted, no matter how
        well-formed it looks. A JSON object that matches NEITHER shape is
        treated as a failed tool call, not as text -- passing it through as
        plain content would leak the model's internal tool-call attempt to
        the customer (Decision 4's incident). Only when NO JSON object is
        found at all is the raw text passed through as legitimate content,
        covering a genuine confirmation-only reply. agents/agent.py's
        pipeline_authority_callback is what actually enforces "a
        tool-expecting turn that got no function_call is replaced with a
        generic apology", based on pipeline state this adapter has no
        access to.
        """
        obj = _extract_first_json_object(raw_text)

        if obj is not None:
            tool_name, args = _normalize_tool_call_obj(obj)

            if tool_name is not None and args is not None:
                if is_confirmation_only:
                    log.warning(
                        "qwen_confirmation_turn_emitted_tool_call: expected plain "
                        "text, got a tool-call attempt (%s): %r", tool_name, raw_text[:300],
                    )
                    return LlmResponse(
                        error_code="QWEN_CONFIRMATION_TURN_TOOL_CALL",
                        error_message=(
                            "Model attempted a tool call on a confirmation-only turn; "
                            "expected plain text."
                        ),
                        model_version=self.model,
                    )
                normalized_args = {k: v for k, v in args.items() if v is not None}
                part = types.Part.from_function_call(name=tool_name, args=normalized_args)
                return LlmResponse(
                    content=types.Content(role="model", parts=[part]),
                    model_version=self.model,
                )

            log.warning("qwen_malformed_tool_call: JSON-shaped output did not match "
                        "either the {tool, args} or {name, arguments} schema: %r", raw_text[:300])
            return LlmResponse(
                error_code="QWEN_MALFORMED_TOOL_CALL",
                error_message="Model output was JSON-shaped but did not match the expected schema.",
                model_version=self.model,
            )

        return LlmResponse(
            content=types.Content(role="model", parts=[types.Part.from_text(text=raw_text)]),
            model_version=self.model,
        )
