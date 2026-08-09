"""
scripts/train_qlora_qwen.py

Phase 3/4 (Qwen fine-tuning): QLoRA SFT training script for Qwen2.5-3B-Instruct.

Trains on the unified SFT format (data/qwen_finetune_sft_{train,val}.jsonl,
built by scripts/build_sft_format.py from Phase 1's train/val/test split):
one row per example = {"messages": [{"role": "system", ...},
{"role": "user", ...}, {"role": "assistant", "content": <target>}]}.
Loss is computed on the assistant turn only (standard SFT completion
masking), covering all three fine-tuning objectives from the same loop:
parameter extraction (Phase 1a), tool-calling (Phase 1b), and intent
reconfirmation (Phase 1c) -- they differ only in what's in the system/user/
assistant slots, not in how they're trained.

4-bit QLoRA (bitsandbytes NF4) + LoRA adapters on attention + MLP
projections, chosen per this session's Phase 2 method-selection writeup
(SESSION_REPORT_2026-08-02_qwen_finetune.md): this machine has a 6GB VRAM
laptop GPU, which cannot hold a 3B model's fp16 weights plus full-fine-tune
or plain-LoRA training overhead with any real headroom -- 4-bit quantizing
the frozen base is what makes training possible here at all, not just a
quality preference.

Usage:
  python -m scripts.train_qlora_qwen --pilot          # ~5-10% subset, sanity check
  python -m scripts.train_qlora_qwen --full            # full training run
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

BASE_MODEL = os.getenv("FINETUNE_BASE_MODEL", "Qwen/Qwen2.5-3B-Instruct")
TRAIN_PATH = Path("data/qwen_finetune_sft_train.jsonl")
VAL_PATH = Path("data/qwen_finetune_sft_val.jsonl")
PILOT_OUTPUT_DIR = Path("data/qwen_lora_pilot")
FULL_OUTPUT_DIR = Path("data/qwen_lora_full")
# The original 768 was wrong by a wide margin: it silently truncated every
# extraction/tool-calling example down to (in most cases) the system prompt
# ALONE, leaving zero completion tokens after masking -- an all -100 labels
# sequence, which is exactly what produces the intermittent NaN loss this
# session's first two pilot attempts both hit. Raising it to 3072 (to fit
# the full production system prompt) then hit a DIFFERENT, harder wall: a
# single-step memory diagnostic on this machine's actual GPU (RTX 3050,
# 6GB) found 2048-token sequences already exceed physical VRAM (running via
# slow WDDM shared-memory spillover) and 2688 fails outright with
# CUBLAS_STATUS_EXECUTION_FAILED. Resolved by shortening the EXTRACTION
# system prompt itself (scripts/build_sft_format.py drops base_prompt.txt
# for that task, keeping only the extraction-relevant instructions) rather
# than the sequence cap -- 1536 is the empirically-validated ceiling (the
# same diagnostic completed one full fwd+bwd+optimizer.step() at 1536,
# 7.28GB peak) with the shortened prompts comfortably under it.
MAX_SEQ_LEN = 1536


def build_model_and_tokenizer(use_dora: bool):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model)

    lora_kwargs = dict(
        r=16,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                         "gate_proj", "up_proj", "down_proj"],
    )
    if use_dora:
        lora_kwargs["use_dora"] = True
    lora_config = LoraConfig(**lora_kwargs)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer


def format_example(example: dict, tokenizer) -> dict:
    """Renders the chat-template'd text and the character offset where the
    assistant turn begins, so the collator can mask everything before it."""
    messages = example["messages"]
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    prefix_messages = messages[:-1]
    prefix_text = tokenizer.apply_chat_template(
        prefix_messages, tokenize=False, add_generation_prompt=True
    )
    return {"text": full_text, "prefix_len_chars": len(prefix_text)}


def tokenize_with_completion_mask(example: dict, tokenizer):
    full_ids = tokenizer(example["text"], truncation=True, max_length=MAX_SEQ_LEN)
    prefix_ids = tokenizer(
        example["text"][: example["prefix_len_chars"]], truncation=True, max_length=MAX_SEQ_LEN
    )
    n_prefix = len(prefix_ids["input_ids"])
    labels = list(full_ids["input_ids"])
    for i in range(min(n_prefix, len(labels))):
        labels[i] = -100
    # Defense in depth against the exact bug this session's first two pilot
    # attempts hit: MAX_SEQ_LEN truncation eating the ENTIRE completion,
    # leaving an all -100 labels sequence -- HF's Trainer can produce NaN
    # loss for a batch containing one, since the per-example token-mean
    # reduction divides by zero valid targets. Surface it loudly and refuse
    # to silently train on it, rather than let it quietly reintroduce the
    # same instability if MAX_SEQ_LEN or the data ever drifts again.
    n_completion = len(labels) - n_prefix
    if n_completion <= 0:
        raise ValueError(
            f"Degenerate example: 0 completion tokens after masking "
            f"(prefix={n_prefix}, full={len(labels)}, MAX_SEQ_LEN={MAX_SEQ_LEN}). "
            f"Task={example.get('task')!r}. This example's system+user text alone "
            f"exceeds MAX_SEQ_LEN -- raise MAX_SEQ_LEN or shorten the prompt."
        )
    full_ids["labels"] = labels
    return full_ids


def run(output_dir: Path, subset_frac: float | None, use_dora: bool, epochs: float):
    model, tokenizer = build_model_and_tokenizer(use_dora)

    data_files = {"train": str(TRAIN_PATH), "validation": str(VAL_PATH)}
    ds = load_dataset("json", data_files=data_files)

    if subset_frac is not None:
        n = max(1, int(len(ds["train"]) * subset_frac))
        ds["train"] = ds["train"].shuffle(seed=20260802).select(range(n))
        n_val = max(1, int(len(ds["validation"]) * subset_frac))
        ds["validation"] = ds["validation"].shuffle(seed=20260802).select(range(n_val))

    ds = ds.map(lambda ex: format_example(ex, tokenizer))
    ds = ds.map(lambda ex: tokenize_with_completion_mask(ex, tokenizer),
                remove_columns=ds["train"].column_names)

    from transformers import DataCollatorForSeq2Seq
    collator = DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100)

    args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=1,
        # Explicit -- HF's default (8) is independent of per_device_train_
        # batch_size and OOM'd the eval pass on this 6GB GPU even though
        # training itself fit fine (caught during this session's pilot run).
        per_device_eval_batch_size=1,
        # Move each eval batch's logits to CPU immediately instead of
        # accumulating all of them on GPU for the whole eval pass -- the
        # other half of the same OOM fix.
        eval_accumulation_steps=1,
        gradient_accumulation_steps=8,
        num_train_epochs=epochs,
        # Lowered from 2e-4 after the pilot's loss spiked to 877.8 with
        # grad_norm collapsing to 0 for several steps afterward (a NaN-event
        # signature, not convergence). Also being re-run with DoRA disabled
        # for this pass to isolate whether DoRA specifically is the
        # instability source, per the Phase 2 write-up's documented
        # DoRA->plain-QLoRA fallback contingency.
        learning_rate=1e-4,
        max_grad_norm=0.3,
        bf16=True,
        logging_steps=5,
        # Step-based, not epoch-based: the full run is a single epoch over
        # ~672 steps at ~154s/step (~29h, measured live from the pilot) --
        # epoch-only checkpointing would mean ZERO recovery point until the
        # entire run finishes. save_steps=20 (~40min cadence, tightened from
        # an initial 50 after the full run actually OOM'd at step 21 --
        # losing under an hour of progress per crash beats losing up to 2h)
        # bounds how much an interrupted run loses; eval_steps=100 gives
        # periodic eval_loss signal through the run without the overhead of
        # every-epoch eval (there's only one epoch anyway).
        save_strategy="steps",
        save_steps=20,
        save_total_limit=3,
        eval_strategy="steps",
        eval_steps=100,
        report_to=[],
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
    )

    from transformers import Trainer
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        data_collator=collator,
    )
    # Resume from the latest step checkpoint if one exists (a ~29h
    # unattended run needs this -- otherwise any interruption means
    # restarting from step 0). transformers' get_last_checkpoint returns
    # None on a fresh output_dir, so this is a no-op for a first run.
    from transformers.trainer_utils import get_last_checkpoint
    last_checkpoint = get_last_checkpoint(str(output_dir)) if output_dir.exists() else None
    if last_checkpoint:
        print(f"Resuming from checkpoint: {last_checkpoint}")
    train_result = trainer.train(resume_from_checkpoint=last_checkpoint)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    metrics_path = output_dir / "train_metrics.json"
    metrics_path.write_text(json.dumps(train_result.metrics, indent=2), encoding="utf-8")
    print(json.dumps(train_result.metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--no-dora", action="store_true",
                         help="fall back to plain QLoRA if peft's DoRA path fails on this machine")
    args = parser.parse_args()

    if args.pilot:
        run(PILOT_OUTPUT_DIR, subset_frac=0.08, use_dora=not args.no_dora, epochs=1.0)
    elif args.full:
        # 1 epoch, not the originally-planned 3: at the pilot's measured
        # ~154s/step throughput (WDDM memory-spillover bound on this 6GB
        # GPU, not something further tuning fixes), 3 epochs over the full
        # 5,374-example train set would be ~86 hours. Scoped down to 1
        # epoch (~29h) as the honest, hardware-driven call -- see
        # SESSION_REPORT_2026-08-02_qwen_finetune.md's Phase 4 section.
        run(FULL_OUTPUT_DIR, subset_frac=None, use_dora=not args.no_dora, epochs=1.0)
    else:
        raise SystemExit("Pass --pilot or --full")
