"""
scripts/train_lora_h100.py

H100 SXM 80GB variant of scripts/train_qlora_qwen.py (the RTX 3050 6GB
QLoRA script, left completely untouched -- this is a SEPARATE script so
that setup keeps working exactly as before). Same base model, same
dataset, same LoRA hyperparameters and target modules, same learning rate
-- only what genuinely needs to change for 80GB VRAM changed:

  RTX 3050 (6GB)                          H100 SXM (80GB)
  ------------------------------------    ------------------------------------
  4-bit QLoRA (bitsandbytes NF4)          Plain LoRA, bf16 base, no quantization
  MAX_SEQ_LEN=1536 (prompt shortened,     MAX_SEQ_LEN=3072 (full production
    base_prompt.txt dropped for            prompt restored: base_prompt.txt +
    the extraction task)                   parameter_extraction_prompt.txt)
  1 epoch (3 would've been ~86h)          3 epochs (the original target)
  batch=1, grad_accum=8                   batch=16, grad_accum=1
  gradient_checkpointing=True             gradient_checkpointing=False
  optim=paged_adamw_8bit                  optim=adamw_torch_fused
  attn: default (eager)                   flash_attention_2 if available, else sdpa

Unchanged on purpose (per explicit instruction -- don't fix what isn't
hardware-driven): dataset (data/qwen_finetune_sft_h100_{train,val}.jsonl,
built by scripts/build_sft_format_h100.py from the SAME Phase 1d split),
completion-only loss masking (identical logic to the 3050 script, including
its degenerate-example assertion), LoRA r=16/alpha=16/dropout=0.05/
use_dora=True, target_modules, learning_rate=1e-4, max_grad_norm=0.3,
save/resume-from-checkpoint plumbing.

Usage (see also README_H100.md):
  python -m scripts.build_sft_format_h100                    # once, before either mode below
  python -m scripts.train_lora_h100 --smoke-test             # ~20 steps, measure throughput/VRAM
  python -m scripts.train_lora_h100 --full                   # full 3-epoch run
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model

BASE_MODEL = os.getenv("FINETUNE_BASE_MODEL", "Qwen/Qwen2.5-3B-Instruct")
TRAIN_PATH = Path("data/qwen_finetune_sft_h100_train.jsonl")
VAL_PATH = Path("data/qwen_finetune_sft_h100_val.jsonl")
SMOKE_OUTPUT_DIR = Path("data/qwen_lora_h100_smoke")
FULL_OUTPUT_DIR = Path("data/qwen_lora_h100_full")

DEFAULT_MAX_SEQ_LEN = 3072


def _pick_attn_implementation() -> str:
    """FlashAttention 2 if the package is actually importable and the GPU
    supports it (Ampere/Hopper+), else fall back to PyTorch's built-in SDPA
    -- never eager, which is materially slower and has no reason to be used
    on an H100. Checked by import, not by trying-and-catching a full model
    load, so a missing/incompatible flash-attn can't leave a half-allocated
    model on the GPU before falling back."""
    try:
        import flash_attn  # noqa: F401
        return "flash_attention_2"
    except ImportError:
        print("flash-attn not importable -- falling back to sdpa "
              "(see README_H100.md for the flash-attn install command if you want it).")
        return "sdpa"


def build_model_and_tokenizer(use_dora: bool, max_seq_len: int):
    attn_impl = _pick_attn_implementation()
    print(f"attn_implementation = {attn_impl}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # No BitsAndBytesConfig, no prepare_model_for_kbit_training (that helper
    # exists specifically to make gradient checkpointing + input-grad flow
    # work through a quantized frozen base -- not applicable here, this is
    # plain bf16 LoRA). device_map="auto" is still fine on a single GPU.
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation=attn_impl,
    )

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
    """Identical to scripts/train_qlora_qwen.py's version -- renders the
    chat-template'd text and the character offset where the assistant turn
    begins, so the collator can mask everything before it."""
    messages = example["messages"]
    full_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    prefix_messages = messages[:-1]
    prefix_text = tokenizer.apply_chat_template(
        prefix_messages, tokenize=False, add_generation_prompt=True
    )
    return {"text": full_text, "prefix_len_chars": len(prefix_text)}


def tokenize_with_completion_mask(example: dict, tokenizer, max_seq_len: int):
    """Identical logic (including the degenerate-example guard) to
    scripts/train_qlora_qwen.py's version -- this is exactly the check that
    caught a real bug during the 3050 script's development (MAX_SEQ_LEN
    truncating the ENTIRE completion away, producing NaN loss). Kept here
    rather than imported so this script has zero import-time dependency on
    the 3050 script beyond the data-builder reuse in build_sft_format_h100.py."""
    full_ids = tokenizer(example["text"], truncation=True, max_length=max_seq_len)
    prefix_ids = tokenizer(
        example["text"][: example["prefix_len_chars"]], truncation=True, max_length=max_seq_len
    )
    n_prefix = len(prefix_ids["input_ids"])
    labels = list(full_ids["input_ids"])
    for i in range(min(n_prefix, len(labels))):
        labels[i] = -100
    n_completion = len(labels) - n_prefix
    if n_completion <= 0:
        raise ValueError(
            f"Degenerate example: 0 completion tokens after masking "
            f"(prefix={n_prefix}, full={len(labels)}, max_seq_len={max_seq_len}). "
            f"Task={example.get('task')!r}."
        )
    full_ids["labels"] = labels
    return full_ids


class ThroughputCallback(TrainerCallback):
    """Runtime logging: GPU model, VRAM allocated/reserved, GPU utilization
    (best-effort via pynvml/nvidia-ml-py if installed, silently omitted
    otherwise -- never blocks training on a missing optional dependency),
    seconds/step, examples/sec, tokens/sec (approximated as examples/sec x
    the dataset's own precomputed average tokens/example -- exact per-batch
    token counting would mean hooking into the dataloader/collator, which
    isn't worth the complexity for a number that's meant to be informative,
    not exact), and estimated remaining time."""

    def __init__(self, avg_tokens_per_example: float, total_steps: int, effective_batch_size: int):
        self.avg_tokens_per_example = avg_tokens_per_example
        self.total_steps = total_steps
        self.effective_batch_size = effective_batch_size
        self._last_step_time = None
        self._gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self._pynvml = pynvml
        except Exception:
            self._nvml_handle = None
            self._pynvml = None

    def _gpu_util(self) -> str:
        if self._nvml_handle is None:
            return "n/a"
        try:
            return f"{self._pynvml.nvmlDeviceGetUtilizationRates(self._nvml_handle).gpu}%"
        except Exception:
            return "n/a"

    def on_step_end(self, args, state, control, **kwargs):
        now = time.time()
        step_seconds = (now - self._last_step_time) if self._last_step_time else None
        self._last_step_time = now
        if step_seconds is None:
            return
        examples_per_sec = self.effective_batch_size / step_seconds
        tokens_per_sec = examples_per_sec * self.avg_tokens_per_example
        steps_remaining = max(0, self.total_steps - state.global_step)
        eta_seconds = steps_remaining * step_seconds
        allocated = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        print(
            f"[step {state.global_step}/{self.total_steps}] "
            f"gpu={self._gpu_name} util={self._gpu_util()} "
            f"vram_alloc={allocated:.1f}GB vram_reserved={reserved:.1f}GB "
            f"s/step={step_seconds:.2f} examples/s={examples_per_sec:.2f} "
            f"tokens/s={tokens_per_sec:.0f} eta={eta_seconds/3600:.2f}h"
        )


def run(
    output_dir: Path,
    epochs: float,
    max_steps: int | None,
    use_dora: bool,
    max_seq_len: int,
    train_batch_size: int,
    eval_batch_size: int,
    grad_accum: int,
) -> None:
    model, tokenizer = build_model_and_tokenizer(use_dora, max_seq_len)

    data_files = {"train": str(TRAIN_PATH), "validation": str(VAL_PATH)}
    ds = load_dataset("json", data_files=data_files)

    ds = ds.map(lambda ex: format_example(ex, tokenizer))
    ds = ds.map(lambda ex: tokenize_with_completion_mask(ex, tokenizer, max_seq_len),
                remove_columns=ds["train"].column_names)

    avg_tokens_per_example = sum(len(x) for x in ds["train"]["input_ids"]) / len(ds["train"])
    print(f"Train examples: {len(ds['train'])}  avg tokens/example: {avg_tokens_per_example:.1f}")

    # Dynamic padding to the longest sequence IN EACH BATCH (not a fixed pad
    # to max_seq_len -- that would waste enormous compute on short intent-
    # classification examples sharing a run with 2,600-token extraction
    # examples). group_by_length buckets similar-length examples into the
    # same batches on top of that, further cutting wasted padding across
    # batches -- the two together are the "dynamic padding/bucketing"
    # throughput optimization asked for, using stock HF/PEFT functionality
    # rather than a custom packing implementation.
    from transformers import DataCollatorForSeq2Seq
    collator = DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100)

    steps_per_epoch = -(-len(ds["train"]) // (train_batch_size * grad_accum))  # ceil
    total_steps = max_steps if max_steps is not None else int(steps_per_epoch * epochs)
    is_smoke_test = max_steps is not None

    # Smoke test: no checkpointing, no eval -- it exists purely to measure
    # throughput/VRAM over ~20 steps before committing to the full run, not
    # to produce a usable artifact. Full run: checkpoint + eval ~10 times
    # over the run (every ~100 steps at the 1,008-step/3-epoch default).
    common_args = dict(
        output_dir=str(output_dir),
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=eval_batch_size,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=epochs,
        max_steps=max_steps if max_steps is not None else -1,
        learning_rate=1e-4,
        max_grad_norm=0.3,
        bf16=True,
        logging_steps=1,
        group_by_length=True,
        report_to=[],
        gradient_checkpointing=False,
        optim="adamw_torch_fused",
    )
    if is_smoke_test:
        args = TrainingArguments(
            save_strategy="no",
            eval_strategy="no",
            **common_args,
        )
    else:
        checkpoint_interval = max(1, total_steps // 10)
        args = TrainingArguments(
            save_strategy="steps",
            save_steps=checkpoint_interval,
            save_total_limit=3,
            eval_strategy="steps",
            eval_steps=checkpoint_interval,
            **common_args,
        )

    from transformers import Trainer
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds["train"],
        eval_dataset=None if is_smoke_test else ds["validation"],
        data_collator=collator,
        callbacks=[ThroughputCallback(avg_tokens_per_example, total_steps,
                                       train_batch_size * grad_accum)],
    )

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
    parser.add_argument("--smoke-test", action="store_true",
                         help="~20 steps only, to measure real throughput/VRAM before the full run")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--no-dora", action="store_true")
    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--train-batch-size", type=int, default=16,
                         help="per_device_train_batch_size (default 16, as specified -- the smoke "
                              "test's VRAM logging is exactly what should decide if this needs "
                              "lowering, with grad-accum raised to compensate)")
    parser.add_argument("--eval-batch-size", type=int, default=8,
                         help="per_device_eval_batch_size (default 8 -- deliberately more "
                              "conservative than train batch: eval has no gradient/optimizer-state "
                              "overhead per example, but cross-entropy logits at max_seq_len x "
                              "vocab_size x batch is still a real chunk of memory. Tune from the "
                              "smoke test's VRAM numbers.")
    parser.add_argument("--grad-accum", type=int, default=1)
    args = parser.parse_args()

    if args.smoke_test:
        run(SMOKE_OUTPUT_DIR, epochs=1.0, max_steps=20, use_dora=not args.no_dora,
            max_seq_len=args.max_seq_len, train_batch_size=args.train_batch_size,
            eval_batch_size=args.eval_batch_size, grad_accum=args.grad_accum)
    elif args.full:
        run(FULL_OUTPUT_DIR, epochs=3.0, max_steps=None, use_dora=not args.no_dora,
            max_seq_len=args.max_seq_len, train_batch_size=args.train_batch_size,
            eval_batch_size=args.eval_batch_size, grad_accum=args.grad_accum)
    else:
        raise SystemExit("Pass --smoke-test or --full")
