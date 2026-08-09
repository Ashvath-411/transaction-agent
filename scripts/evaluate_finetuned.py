"""
scripts/evaluate_finetuned.py

Phase 5 (Qwen fine-tuning): evaluates a trained LoRA adapter against a
held-out test split, comparing base Qwen2.5-3B-Instruct (no adapter) vs.
fine-tuned (base + adapter), broken down by task (extraction /
tool_calling / intent_reconfirm / intent_query_only).

Grading is generation-based, not loss-based: for every test row, the
model actually GENERATES a completion (temperature 0), which is then
parsed and compared against the ground-truth target. This measures
structured-extraction correctness (did the right merchant/date/amount/
category/tool/args come out), not perplexity or training loss -- loss
tells you the model is fitting the training distribution, not that its
JSON output is right.

Precision: --precision bf16 (default) loads the base model unquantized in
bf16, matching how scripts/train_lora_h100.py actually trains -- REQUIRED
for evaluating an H100 bf16-LoRA adapter correctly; a LoRA adapter's
weights are only mathematically equivalent to what was trained when
composed against the SAME base precision the training run merged against.
Loading a bf16-trained adapter onto a 4-bit-quantized base introduces a
real, silent mismatch (quantization shifts the base weights the adapter's
low-rank update was fit against). --precision 4bit is kept for evaluating
the older RTX 3050 QLoRA pilot adapter (data/qwen_lora_pilot), which WAS
trained against a 4-bit base and should be evaluated the same way.

Three complementary metrics per task, not just one pass/fail number:
  - exact_match: the full parsed JSON object (or, for intent tasks, the
    string) matches exactly -- strict, matches the routing-only philosophy
    tests/test_e2e_resolution.py already uses elsewhere in this repo.
  - json_valid: did the output even parse as JSON at all (extraction/
    tool_calling only) -- a model that's fluent but structurally broken
    shows up here even if it never gets exact_match.
  - field_accuracy: fraction of the EXPECTED object's (possibly nested)
    leaf fields the prediction got right, averaged across examples --
    mirrors this repo's own tests/test_pipeline_accuracy_stats.py "filter
    accuracy" style grading. A model that gets 9/10 fields right shows as
    90% here, not a flat 0% the way exact_match alone would score it --
    much more informative for judging real extraction quality.

A Sarvam column is intentionally NOT computed by this script: that
requires live API calls through the actual production pipeline
(extractors/parameter_extractor.py / agents/agent.py), a different code
path than this script's direct model.generate() comparison. See
SESSION_REPORT_2026-08-02_qwen_finetune.md's Phase 5 section for how that
side of the comparison was actually run.

Usage:
  # H100 bf16 LoRA adapter against the H100 test set (full prompt):
  python -m scripts.evaluate_finetuned --adapter data/qwen_lora_h100_full \
      --test-path data/qwen_finetune_sft_h100_test.jsonl --precision bf16

  # Base model only (no adapter), same test set, for the fine-tuned-vs-base delta:
  python -m scripts.evaluate_finetuned --test-path data/qwen_finetune_sft_h100_test.jsonl --precision bf16

  # Old RTX 3050 QLoRA pilot adapter (kept working, different base precision):
  python -m scripts.evaluate_finetuned --adapter data/qwen_lora_pilot --precision 4bit
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_TEST_PATH = Path("data/qwen_finetune_sft_h100_test.jsonl")


def load_model(adapter_path: str | None, precision: str):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    if precision == "bf16":
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, torch_dtype=torch.bfloat16, device_map="auto",
        )
    elif precision == "4bit":
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, quantization_config=bnb_config, device_map="auto", torch_dtype=torch.bfloat16,
        )
    else:
        raise ValueError(f"unknown precision {precision!r}, expected bf16 or 4bit")

    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, messages: list[dict], max_new_tokens=200) -> str:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                              pad_token_id=tokenizer.eos_token_id)
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return text.strip()


def _flatten(obj, prefix: str = "") -> dict:
    """Recursively flattens a JSON-like structure into {path: leaf_value},
    e.g. {"args": {"merchant": "Amazon"}} -> {"args.merchant": "Amazon"}.
    Lists are compared as whole values (not further flattened) -- this
    dataset's list-typed fields (category, exclude_merchants, ...) are
    small and order-meaningful, so element-wise diffing isn't worth the
    complexity it'd add here."""
    flat = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            flat.update(_flatten(v, f"{prefix}.{k}" if prefix else k))
    else:
        flat[prefix] = obj
    return flat


def field_level_score(predicted_obj: dict, expected_obj: dict) -> tuple[float, int, int]:
    """Returns (fraction_correct, correct_count, total_expected_fields),
    scored against the EXPECTED object's fields (that's the ground-truth
    schema -- a prediction inventing extra fields not in expected doesn't
    inflate the denominator, but also isn't rewarded; this measures recall
    + correctness on what SHOULD have been extracted)."""
    expected_flat = _flatten(expected_obj)
    predicted_flat = _flatten(predicted_obj)
    if not expected_flat:
        return (1.0, 0, 0)
    correct = sum(1 for k, v in expected_flat.items() if predicted_flat.get(k) == v)
    return (correct / len(expected_flat), correct, len(expected_flat))


def grade(task: str, predicted: str, expected: str) -> dict:
    if task in ("intent_reconfirm", "intent_query_only"):
        exact = predicted.strip().lower() == expected.strip().lower()
        return {"exact_match": exact, "json_valid": None, "field_accuracy": 1.0 if exact else 0.0}

    try:
        p = json.loads(predicted)
        json_valid = True
    except json.JSONDecodeError:
        p = None
        json_valid = False
    e = json.loads(expected)  # ground truth is always well-formed by construction

    exact = json_valid and p == e
    field_acc, correct_n, total_n = field_level_score(p if json_valid else {}, e)
    return {
        "exact_match": exact, "json_valid": json_valid, "field_accuracy": field_acc,
        "field_correct": correct_n, "field_total": total_n,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", default=None, help="path to LoRA adapter dir; omit for base model")
    parser.add_argument("--precision", choices=["bf16", "4bit"], default="bf16",
                         help="bf16 (default) for the H100 adapter -- MUST match how it was trained. "
                              "4bit only for the older RTX 3050 QLoRA pilot adapter.")
    parser.add_argument("--test-path", default=str(DEFAULT_TEST_PATH))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default="data/qwen_finetune_eval_results.json")
    args = parser.parse_args()

    rows = [json.loads(l) for l in open(args.test_path, encoding="utf-8")]
    if args.limit:
        rows = rows[: args.limit]

    model, tokenizer = load_model(args.adapter, args.precision)

    results = []
    by_task: dict[str, list[dict]] = {}
    for row in rows:
        messages = row["messages"]
        prefix = messages[:-1]
        expected = messages[-1]["content"]
        predicted = generate(model, tokenizer, prefix)
        g = grade(row["task"], predicted, expected)
        by_task.setdefault(row["task"], []).append(g)
        results.append({
            "task": row["task"], "predicted": predicted, "expected": expected, **g,
        })

    def summarize(rows_g: list[dict]) -> dict:
        n = len(rows_g)
        exact_n = sum(1 for r in rows_g if r["exact_match"])
        json_rows = [r for r in rows_g if r["json_valid"] is not None]
        summary = {
            "n": n,
            "exact_match_pct": round(100 * exact_n / n, 2) if n else 0,
            "avg_field_accuracy_pct": round(100 * sum(r["field_accuracy"] for r in rows_g) / n, 2) if n else 0,
        }
        if json_rows:
            valid_n = sum(1 for r in json_rows if r["json_valid"])
            summary["json_valid_pct"] = round(100 * valid_n / len(json_rows), 2)
        return summary

    summary = {task: summarize(rows_g) for task, rows_g in by_task.items()}
    summary["overall"] = summarize(results)

    out_path = Path(args.out)
    out_path.write_text(json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False),
                         encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nFull results written to {out_path}")


if __name__ == "__main__":
    main()
