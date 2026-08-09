"""
scripts/merge_lora_h100.py

Merges the H100 LoRA adapter into the base Qwen2.5-3B-Instruct weights,
producing a plain (non-PEFT) model for deployment -- e.g. as the input to
a llama.cpp GGUF conversion for Ollama (this project's actual production
serving path for MODEL_BACKEND=llama, per README.md).

SAFETY: this script NEVER writes into the adapter directory it reads from.
It only ever writes to --output (a fresh directory, default
data/qwen_lora_h100_merged/), and refuses to run if that output directory
already exists and is non-empty (use --force to override). The adapter
itself is left completely untouched -- you still want it separately even
after merging: it's ~124MB vs. the ~6GB merged model, easy to keep around
for re-merging against a different base later or for continued training.

Checks free disk space BEFORE loading anything, since this is meant to run
on a 60GB container instance: needs room for the base model (~6GB, likely
already in the HF cache from training) AND the merged output (~6GB) AND a
safety margin. Aborts with a clear message rather than filling the disk
mid-merge if there isn't enough.

Usage:
  python -m scripts.merge_lora_h100 --adapter data/qwen_lora_h100_full
  python -m scripts.merge_lora_h100 --adapter data/qwen_lora_h100_full --output /workspace/qwen_merged
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_OUTPUT = Path("data/qwen_lora_h100_merged")

# Base model download/cache (~6GB for a 3B model in bf16/fp16 safetensors,
# already present if this runs on the same instance that trained) + merged
# output (~6GB) + margin for tokenizer/config files and filesystem overhead.
MIN_FREE_GB = 15.0


def check_disk_space(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(path.parent)
    free_gb = usage.free / 1e9
    total_gb = usage.total / 1e9
    print(f"Disk: {free_gb:.1f}GB free / {total_gb:.1f}GB total at {path.parent}")
    if free_gb < MIN_FREE_GB:
        print(
            f"ABORTING: only {free_gb:.1f}GB free, need at least {MIN_FREE_GB}GB "
            f"for a safe merge (base model + merged output + margin). "
            f"Free up space (e.g. remove intermediate checkpoint-* dirs you've "
            f"already copied off) before re-running.",
            file=sys.stderr,
        )
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", required=True, help="path to the trained LoRA adapter dir")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--force", action="store_true",
                         help="overwrite --output even if it already exists and is non-empty")
    args = parser.parse_args()

    adapter_path = Path(args.adapter)
    output_path = Path(args.output)

    if not adapter_path.exists():
        print(f"ABORTING: adapter path {adapter_path} does not exist.", file=sys.stderr)
        sys.exit(1)

    if output_path.exists() and any(output_path.iterdir()) and not args.force:
        print(
            f"ABORTING: output dir {output_path} already exists and is non-empty. "
            f"Pass --force to overwrite it, or pick a different --output. "
            f"(The adapter at {adapter_path} is never touched by this script either way.)",
            file=sys.stderr,
        )
        sys.exit(1)

    check_disk_space(output_path)

    print(f"Loading base model {BASE_MODEL} in bf16...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.bfloat16, device_map="auto",
    )

    print(f"Loading adapter from {adapter_path} (read-only, never modified)...")
    model = PeftModel.from_pretrained(base_model, str(adapter_path))

    print("Merging adapter into base weights...")
    merged = model.merge_and_unload()

    output_path.mkdir(parents=True, exist_ok=True)
    print(f"Saving merged model to {output_path}...")
    merged.save_pretrained(str(output_path), safe_serialization=True)
    tokenizer.save_pretrained(str(output_path))

    usage_after = shutil.disk_usage(output_path)
    print(f"Done. Disk free after merge: {usage_after.free / 1e9:.1f}GB")
    print(f"Merged model: {output_path}")
    print(f"Original adapter (untouched): {adapter_path}")


if __name__ == "__main__":
    main()
