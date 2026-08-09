"""
scripts/audit_ood_eval_overlap.py

Mandatory contamination check for data/qwen_ood_adversarial_eval.jsonl
(the new OOD/adversarial eval set) against:
  - data/qwen_finetune_{train,val,test}.jsonl (Phase 1d's pooled train/val/
    test split -- the actual fine-tuning data)
  - tests/adversarial_robustness_set_v2.json (the existing intent-
    classification disjoint set -- different layer, but same "hard human
    phrasing" territory, worth checking independently)

Same methodology as scripts/phase1d_split_and_verify.py: normalized-text
exact match (lowercased, whitespace-collapsed, punctuation-stripped) plus
a difflib SequenceMatcher near-duplicate sweep at the same 0.90 threshold
used there, for consistency across this project's contamination checks.

Usage: python -m scripts.audit_ood_eval_overlap
"""
from __future__ import annotations

import difflib
import json
import re
from collections import defaultdict
from pathlib import Path

NEAR_DUP_THRESHOLD = 0.90

OOD_PATH = Path("data/qwen_ood_adversarial_eval.jsonl")
TRAIN_VAL_TEST_PATHS = [
    Path("data/qwen_finetune_train.jsonl"),
    Path("data/qwen_finetune_val.jsonl"),
    Path("data/qwen_finetune_test.jsonl"),
]
ADV_V2_PATH = Path("tests/adversarial_robustness_set_v2.json")
REPORT_PATH = Path("data/qwen_ood_adversarial_eval_contamination_report.txt")


def normalize(text: str) -> str:
    t = text.lower().strip()
    t = re.sub(r"[^a-z0-9\s]", "", t)
    t = re.sub(r"\s+", " ", t)
    return t


def load_ood_queries() -> list[dict]:
    return [json.loads(l) for l in open(OOD_PATH, encoding="utf-8")]


def load_train_val_test_texts() -> list[str]:
    texts = []
    for path in TRAIN_VAL_TEST_PATHS:
        for line in open(path, encoding="utf-8"):
            row = json.loads(line)
            texts.append(row["text"])
    return texts


def load_adv_v2_texts() -> list[str]:
    data = json.loads(ADV_V2_PATH.read_text(encoding="utf-8"))
    cases = data.get("cases", data) if isinstance(data, dict) else data
    return [c["query"] for c in cases if isinstance(c, dict) and c.get("query")]


def find_near_duplicates(pool_norms: list[tuple[str, str]], external_norms: list[str]) -> list[tuple[str, str, str, float]]:
    """pool_norms: [(case_id, normalized_query), ...]. Bucketed by first-3-chars."""
    buckets: dict[str, list[str]] = defaultdict(list)
    for e in external_norms:
        buckets[e[:3]].append(e)

    hits = []
    for case_id, p in pool_norms:
        for e in buckets.get(p[:3], []):
            ratio = difflib.SequenceMatcher(None, p, e).ratio()
            if ratio >= NEAR_DUP_THRESHOLD:
                hits.append((case_id, p, e, ratio))
    return hits


def main() -> None:
    ood_cases = load_ood_queries()
    ood_norms = [(c["id"], normalize(c["query"])) for c in ood_cases]

    train_val_test_texts = load_train_val_test_texts()
    train_val_test_norms = [normalize(t) for t in train_val_test_texts]

    adv_v2_texts = load_adv_v2_texts()
    adv_v2_norms = [normalize(t) for t in adv_v2_texts]

    # Exact-normalized-match check (cheap, catches the obvious case first).
    train_val_test_norm_set = set(train_val_test_norms)
    adv_v2_norm_set = set(adv_v2_norms)
    exact_vs_tvt = [(cid, q) for cid, q in ood_norms if q in train_val_test_norm_set]
    exact_vs_adv = [(cid, q) for cid, q in ood_norms if q in adv_v2_norm_set]

    # Near-duplicate sweep.
    near_vs_tvt = find_near_duplicates(ood_norms, train_val_test_norms)
    near_vs_adv = find_near_duplicates(ood_norms, adv_v2_norms)

    lines = [
        "OOD/adversarial eval set -- contamination audit",
        "=" * 88,
        f"OOD eval set: {len(ood_cases)} cases ({OOD_PATH})",
        f"Compared against: {len(train_val_test_texts)} train/val/test texts, "
        f"{len(adv_v2_texts)} adversarial_robustness_set_v2.json queries",
        f"Near-duplicate threshold: SequenceMatcher ratio >= {NEAR_DUP_THRESHOLD}",
        "",
        f"EXACT (normalized) matches vs train/val/test: {len(exact_vs_tvt)}",
        f"EXACT (normalized) matches vs adversarial_robustness_set_v2.json: {len(exact_vs_adv)}",
        f"NEAR-duplicates vs train/val/test: {len(near_vs_tvt)}",
        f"NEAR-duplicates vs adversarial_robustness_set_v2.json: {len(near_vs_adv)}",
        "",
    ]

    if exact_vs_tvt or exact_vs_adv or near_vs_tvt or near_vs_adv:
        lines.append("DETAILS:")
        for cid, q in exact_vs_tvt:
            lines.append(f"  [EXACT vs train/val/test] {cid}: {q!r}")
        for cid, q in exact_vs_adv:
            lines.append(f"  [EXACT vs adv_v2] {cid}: {q!r}")
        for cid, p, e, ratio in near_vs_tvt:
            lines.append(f"  [NEAR vs train/val/test] {cid} ratio={ratio:.3f}: {p!r} ~= {e!r}")
        for cid, p, e, ratio in near_vs_adv:
            lines.append(f"  [NEAR vs adv_v2] {cid} ratio={ratio:.3f}: {p!r} ~= {e!r}")
        lines.append("")
        lines.append("ACTION NEEDED: review/remove/rewrite the flagged cases above before trusting this eval set.")
        verdict = "CONTAMINATION FOUND"
    else:
        lines.append("CLEAN -- zero exact or near-duplicate matches against either source.")
        verdict = "CLEAN"

    report = "\n".join(lines)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nVerdict: {verdict}")
    print(f"Report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
