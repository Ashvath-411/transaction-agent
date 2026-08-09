"""
scripts/evaluate_ood.py

Evaluates a trained LoRA adapter (or the base model alone) against
data/qwen_ood_adversarial_eval.jsonl -- the standalone OOD/adversarial
eval set built by scripts/generate_ood_eval_set.py, deliberately disjoint
from all training/val/test data and from tests/adversarial_robustness_set_
v2.json (see scripts/audit_ood_eval_overlap.py; ground-truth provenance
and the flagged-for-review cases are in scripts/flag_ood_review_cases.py's
output, data/qwen_ood_review_cases.md).

Two independent measurements, since they test two different, independently
-deployed components of this project's architecture (see README.md):

1. INTENT accuracy -- runs the LIVE deterministic RAG classifier (nodes.
   intent_node, the SAME one the real pipeline always uses first) against
   every case's ground-truth intent. Needs no checkpoint, no GPU, and can
   be run standalone with --intent-only at any time (e.g. while an H100
   training run is still in progress) since it never touches the model
   being fine-tuned.

2. PARAMETER EXTRACTION quality -- the fine-tuned (or base) model
   GENERATES a completion for each case (given the ground-truth intent, the
   same "Detected Intent: X" context production always supplies), which is
   parsed and graded against the ground-truth `expected` structured output.
   This is generation-based task-correctness grading, not loss -- see
   scripts/evaluate_finetuned.py's docstring for why that distinction
   matters. Metrics, per category AND per intent:
     - merchant / start_date / end_date / amount / transaction_type /
       category / decline_type field accuracy (each graded independently,
       so a wrong date doesn't hide a correct merchant)
     - amount_operator_accuracy: whether the min_amount/max_amount
       NULL-vs-SET *pattern* matches expected (floor-only vs ceiling-only
       vs range vs neither), independent of whether the VALUES are also
       right -- distinguishes "extracted the wrong shape of constraint"
       from "extracted the right shape with a wrong number"
     - json_valid: did it parse as JSON at all
     - exact_match / full_query_success: the ENTIRE expected object matches,
       including fields that should be null (a model that invents a value
       for a field the query never mentioned is WRONG here, not given
       partial credit -- see field_level_score's docstring)
     - avg_field_accuracy: fraction of expected's fields correct, averaged

Context-dependent cases (category=conversational_contextual) have their
prior turn's query + resolved filters folded into the user-turn prompt
text explicitly (see build_user_message()), since this evaluates the
extractor in isolation, not through the full pipeline's conversation_
resolver/transaction_selector state machinery.

Usage:
  # Intent accuracy only, no GPU/checkpoint needed, safe to run anytime:
  python -m scripts.evaluate_ood --intent-only

  # Full run against a completed H100 adapter:
  python -m scripts.evaluate_ood --adapter data/qwen_lora_h100_full --precision bf16

  # Base model only (no adapter), for the fine-tuned-vs-base delta:
  python -m scripts.evaluate_ood --precision bf16
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

OOD_PATH = Path("data/qwen_ood_adversarial_eval.jsonl")
BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"

EXTRACTION_FIELDS = [
    "start_date", "end_date", "merchant", "merchants", "category",
    "transaction_type", "decline_type", "min_amount", "max_amount",
    "exclude_merchants", "exclude_categories", "clauses",
]


def load_cases() -> list[dict]:
    return [json.loads(l) for l in open(OOD_PATH, encoding="utf-8")]


# ── Intent accuracy (no model/checkpoint needed) ─────────────────────────────

def run_intent_eval(cases: list[dict], out_path: str) -> dict:
    from nodes.intent_node import intent_node

    rows = []
    by_category: dict[str, list[bool]] = {}
    by_intent: dict[str, list[bool]] = {}
    for c in cases:
        pred = intent_node(c["query"])
        correct = pred.get("intent") == c["intent"]
        rows.append({
            "id": c["id"], "category": c["category"], "query": c["query"],
            "expected_intent": c["intent"], "predicted_intent": pred.get("intent"),
            "tier": pred.get("decision"), "confidence": pred.get("confidence"),
            "correct": correct,
        })
        by_category.setdefault(c["category"], []).append(correct)
        by_intent.setdefault(c["intent"], []).append(correct)

    def pct(bools): return round(100 * sum(bools) / len(bools), 2) if bools else 0

    summary = {
        "overall": {"n": len(rows), "accuracy_pct": pct([r["correct"] for r in rows])},
        "by_category": {k: {"n": len(v), "accuracy_pct": pct(v)} for k, v in sorted(by_category.items())},
        "by_intent": {k: {"n": len(v), "accuracy_pct": pct(v)} for k, v in sorted(by_intent.items())},
    }
    Path(out_path).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== INTENT ACCURACY (live RAG classifier, no checkpoint) ===")
    print(json.dumps(summary, indent=2))
    print(f"\nFull results: {out_path}")
    return summary


# ── Parameter extraction quality (needs the model) ───────────────────────────

def load_model(adapter_path: str | None, precision: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if precision == "bf16":
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16, device_map="auto")
    elif precision == "4bit":
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=bnb, device_map="auto", torch_dtype=torch.bfloat16)
    else:
        raise ValueError(precision)

    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def build_system_prompt(intent: str) -> str:
    base = Path("prompts/base_prompt.txt").read_text(encoding="utf-8")
    extraction = Path("prompts/parameter_extraction_prompt.txt").read_text(encoding="utf-8")
    return base + "\n\n" + extraction + f"\n\nDetected Intent: {intent.upper()}"


def build_user_message(case: dict) -> str:
    if not case.get("context"):
        return case["query"]
    ctx = case["context"]
    resolved = {k: v for k, v in ctx["prior_filters"].items() if v is not None}
    return (
        f"[Earlier in this conversation, the customer asked: \"{ctx['prior_query']}\" "
        f"-- resolved filters at that point: {json.dumps(resolved, ensure_ascii=False)}]\n\n"
        f"Customer now says: {case['query']}"
    )


def generate(model, tokenizer, system_prompt: str, user_message: str, max_new_tokens=200) -> str:
    import torch
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_message}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def _flatten(obj, prefix: str = "") -> dict:
    flat = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            flat.update(_flatten(v, f"{prefix}.{k}" if prefix else k))
    else:
        flat[prefix] = obj
    return flat


def _amount_pattern(expected: dict) -> str:
    has_min = expected.get("min_amount") is not None
    has_max = expected.get("max_amount") is not None
    if has_min and has_max:
        return "range"
    if has_min:
        return "floor"
    if has_max:
        return "ceiling"
    return "none"


FIELD_GROUPS = {
    "merchant": ["merchant", "merchants"],
    "start_date": ["start_date"],
    "end_date": ["end_date"],
    "category": ["category"],
    "transaction_type": ["transaction_type"],
    "decline_type": ["decline_type"],
    "amount_value": ["min_amount", "max_amount"],
    "exclusions": ["exclude_merchants", "exclude_categories"],
    "clauses": ["clauses"],
}


def grade_extraction(predicted_text: str, expected: dict) -> dict:
    try:
        predicted = json.loads(predicted_text)
        json_valid = True
    except json.JSONDecodeError:
        predicted = {}
        json_valid = False

    expected_flat = _flatten(expected)
    predicted_flat = _flatten(predicted) if json_valid else {}

    per_field_group: dict[str, bool] = {}
    for group, keys in FIELD_GROUPS.items():
        group_keys = [k for k in expected_flat if k.split(".")[0] in keys]
        if not group_keys:
            per_field_group[group] = True  # nothing expected in this group -> trivially fine unless predicted invents one
            invented = any(k.split(".")[0] in keys and v is not None for k, v in predicted_flat.items())
            if invented:
                per_field_group[group] = False
            continue
        per_field_group[group] = all(predicted_flat.get(k) == expected_flat.get(k) for k in group_keys)

    correct_fields = sum(1 for k, v in expected_flat.items() if predicted_flat.get(k) == v)
    field_accuracy = correct_fields / len(expected_flat) if expected_flat else 1.0

    exact_match = json_valid and predicted == expected

    exp_pattern = _amount_pattern(expected)
    pred_pattern = _amount_pattern(predicted) if json_valid else "none"
    amount_operator_correct = exp_pattern == pred_pattern

    return {
        "json_valid": json_valid,
        "exact_match": exact_match,
        "field_accuracy": round(field_accuracy, 4),
        "amount_operator_correct": amount_operator_correct,
        **{f"field_{g}_correct": v for g, v in per_field_group.items()},
    }


def run_extraction_eval(cases: list[dict], adapter: str | None, precision: str, out_path: str, limit: int | None) -> dict:
    if limit:
        cases = cases[:limit]

    model, tokenizer = load_model(adapter, precision)

    rows = []
    for c in cases:
        system_prompt = build_system_prompt(c["intent"])
        user_message = build_user_message(c)
        predicted_text = generate(model, tokenizer, system_prompt, user_message)
        grading = grade_extraction(predicted_text, c["expected"])
        rows.append({
            "id": c["id"], "category": c["category"], "query": c["query"], "intent": c["intent"],
            "predicted_raw": predicted_text, "expected": c["expected"], **grading,
        })

    def summarize(rows_g: list[dict]) -> dict:
        n = len(rows_g)
        if n == 0:
            return {"n": 0}
        out = {
            "n": n,
            "json_valid_pct": round(100 * sum(r["json_valid"] for r in rows_g) / n, 2),
            "exact_match_pct": round(100 * sum(r["exact_match"] for r in rows_g) / n, 2),
            "avg_field_accuracy_pct": round(100 * sum(r["field_accuracy"] for r in rows_g) / n, 2),
            "amount_operator_accuracy_pct": round(100 * sum(r["amount_operator_correct"] for r in rows_g) / n, 2),
            "full_query_success_pct": round(100 * sum(r["exact_match"] for r in rows_g) / n, 2),
        }
        for g in FIELD_GROUPS:
            key = f"field_{g}_correct"
            out[f"{g}_accuracy_pct"] = round(100 * sum(r[key] for r in rows_g) / n, 2)
        return out

    by_category: dict[str, list[dict]] = {}
    by_intent: dict[str, list[dict]] = {}
    for r in rows:
        by_category.setdefault(r["category"], []).append(r)
        by_intent.setdefault(r["intent"], []).append(r)

    summary = {
        "overall": summarize(rows),
        "by_category": {k: summarize(v) for k, v in sorted(by_category.items())},
        "by_intent": {k: summarize(v) for k, v in sorted(by_intent.items())},
    }

    Path(out_path).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== PARAMETER EXTRACTION QUALITY ===")
    print(json.dumps(summary["overall"], indent=2))
    print("\nBy category:")
    print(json.dumps(summary["by_category"], indent=2))
    print(f"\nFull results: {out_path}")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--precision", choices=["bf16", "4bit"], default="bf16")
    parser.add_argument("--intent-only", action="store_true",
                         help="only run the live RAG intent-classification check (no GPU/checkpoint needed)")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out-prefix", default="data/qwen_ood_eval_results")
    args = parser.parse_args()

    cases = load_cases()
    print(f"Loaded {len(cases)} OOD eval cases from {OOD_PATH}")

    run_intent_eval(cases, f"{args.out_prefix}_intent.json")
    if not args.intent_only:
        run_extraction_eval(cases, args.adapter, args.precision, f"{args.out_prefix}_extraction.json", args.limit)


if __name__ == "__main__":
    main()
