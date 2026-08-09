"""
scripts/build_sft_format.py

Converts Phase 1d's train/val/test JSONL (data/qwen_finetune_{train,val,
test}.jsonl -- one row per distinct query text, tagged by which Phase 1
sub-phase produced it, with that sub-phase's own payload shape) into the
unified chat-message SFT format scripts/train_qlora_qwen.py trains on:
{"messages": [{"role": "system", ...}, {"role": "user", ...},
{"role": "assistant", "content": <target text>}]}.

System prompts reuse the ACTUAL production prompt files (prompts/
base_prompt.txt, prompts/parameter_extraction_prompt.txt) rather than
inventing new instruction text, so training distribution matches what the
live tool-selection/extraction calls actually see.

Usage: python -m scripts.build_sft_format
"""
from __future__ import annotations

import json
from pathlib import Path

SPLIT_FILES = {
    "train": Path("data/qwen_finetune_train.jsonl"),
    "val": Path("data/qwen_finetune_val.jsonl"),
    "test": Path("data/qwen_finetune_test.jsonl"),
}
OUT_FILES = {
    "train": Path("data/qwen_finetune_sft_train.jsonl"),
    "val": Path("data/qwen_finetune_sft_val.jsonl"),
    "test": Path("data/qwen_finetune_sft_test.jsonl"),
}

# Production's real build_system_prompt() (extractors/parameter_extractor.py)
# concatenates base_prompt.txt + parameter_extraction_prompt.txt (~1,175 +
# ~1,289 = ~2,600 tokens measured against the real tokenizer). Deliberately
# NOT matched exactly here: empirically measured on this session's actual
# training hardware (RTX 3050, 6GB VRAM) that even 2,048-token sequences
# already exceed physical VRAM and only "work" via Windows WDDM's slow
# shared-memory spillover, and 2,688 tokens fails outright
# (CUBLAS_STATUS_EXECUTION_FAILED). base_prompt.txt is tool-selection/
# security content ("tool rules + security" per README.md) -- not
# extraction-task logic, which lives entirely in parameter_extraction_
# prompt.txt -- so dropping it for the EXTRACTION training examples trades
# a small amount of prompt fidelity for actually being able to train on
# this hardware at all. TOOL_SELECTION_SYSTEM below intentionally keeps
# base_prompt.txt, since tool-selection IS what it covers.
EXTRACTION_SYSTEM = Path("prompts/parameter_extraction_prompt.txt").read_text(encoding="utf-8")

TOOL_SELECTION_SYSTEM = Path("prompts/base_prompt.txt").read_text(encoding="utf-8")

INTENT_RECONFIRM_WITH_RAG_SYSTEM = (
    "You are the intent-reconfirmation safety net for the HDFC Bank Credit Card "
    "Transaction Agent. A retrieval classifier has already guessed the customer's "
    "intent but its confidence is in the uncertain 0.65-0.90 band. Read the "
    "customer's message and the classifier's guess, then output the single "
    "correct final intent: one of inquire, decline, dispute, out_of_scope, cancel. "
    "The classifier's guess may be right or wrong -- do not just repeat it if the "
    "message clearly indicates otherwise. Output ONLY the intent word, nothing else."
)

INTENT_QUERY_ONLY_SYSTEM = (
    "You are the intent classifier for the HDFC Bank Credit Card Transaction "
    "Agent. Read the customer's message and output the single correct intent: "
    "one of inquire, decline, dispute, out_of_scope, cancel. Output ONLY the "
    "intent word, nothing else."
)


def build_messages(row: dict) -> dict | None:
    phase = row["phase"]
    payload = row["payload"]

    if phase == "1a_extraction":
        target = payload["target"]
        return {
            "messages": [
                {"role": "system", "content": EXTRACTION_SYSTEM
                    + f"\n\nDetected Intent: {payload['intent'].upper()}"},
                {"role": "user", "content": payload["query"]},
                {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
            ],
            "task": "extraction",
        }

    if phase == "1b_multiturn":
        turn = payload["turn"]
        expected = turn.get("expected")
        if not expected:
            return None  # non-terminal system/clarify turns aren't training targets
        conv = payload["conversation"]
        candidates = None
        for t in conv["turns"]:
            if t.get("role") == "system" and "candidates" in t:
                candidates = t["candidates"]
        context = f"CURRENT TURN DATA\nintent: {conv['intent']}\n"
        if candidates:
            context += f"candidates shown to customer: {json.dumps(candidates, default=str)}\n"
        if "resolved" in expected and expected["resolved"]:
            assistant_content = json.dumps(
                {"tool": expected["tool"], "args": expected["args"]}, ensure_ascii=False
            )
        elif expected.get("status") == "clarify":
            assistant_content = json.dumps({"status": "clarify"})
        else:
            assistant_content = json.dumps(
                {"tool": expected.get("tool"), "args": expected.get("args", {})},
                ensure_ascii=False,
            )
        return {
            "messages": [
                {"role": "system", "content": TOOL_SELECTION_SYSTEM + "\n\n" + context},
                {"role": "user", "content": turn["text"]},
                {"role": "assistant", "content": assistant_content},
            ],
            "task": "tool_calling",
        }

    if phase == "1c_intent_llm_tier":
        context = (
            f"\n\nCURRENT TURN DATA\nretrieval classifier predicted: {payload['rag_predicted_intent']} "
            f"(confidence {payload['rag_confidence']:.3f}, uncertain tier)"
        )
        return {
            "messages": [
                {"role": "system", "content": INTENT_RECONFIRM_WITH_RAG_SYSTEM + context},
                {"role": "user", "content": payload["query"]},
                {"role": "assistant", "content": payload["expected_intent"]},
            ],
            "task": "intent_reconfirm",
        }

    if phase == "1c_intent_query_only":
        return {
            "messages": [
                {"role": "system", "content": INTENT_QUERY_ONLY_SYSTEM},
                {"role": "user", "content": payload["query"]},
                {"role": "assistant", "content": payload["expected_intent"]},
            ],
            "task": "intent_query_only",
        }

    raise ValueError(f"unknown phase {phase!r}")


def main() -> None:
    counts = {}
    for split, path in SPLIT_FILES.items():
        rows = [json.loads(line) for line in open(path, encoding="utf-8")]
        out_rows = []
        skipped = 0
        for row in rows:
            built = build_messages(row)
            if built is None:
                skipped += 1
                continue
            out_rows.append(built)
        with open(OUT_FILES[split], "w", encoding="utf-8") as f:
            for r in out_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts[split] = {"written": len(out_rows), "skipped_non_terminal": skipped}
        print(f"{split}: wrote {len(out_rows)} SFT rows to {OUT_FILES[split]} "
              f"(skipped {skipped} non-terminal turns)")

    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
