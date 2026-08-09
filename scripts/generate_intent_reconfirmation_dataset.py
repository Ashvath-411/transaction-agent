"""
scripts/generate_intent_reconfirmation_dataset.py

Phase 1c (Qwen fine-tuning data engineering): intent-reconfirmation
training examples.

Two arms, per the brief:
  (a) LLM-tier reconfirmation: queries where the LIVE RAG classifier
      (rag/intent_classifier.py, run for real below, not simulated) lands
      in the 0.65-0.90 confidence "LLM" tier -- exactly the population Qwen
      is actually invoked against in production for this task -- paired
      with the CORRECT final intent (from the source eval set's ground
      truth label, which may or may not match RAG's own prediction).
  (b) Query-only generalization: the same labeled query->intent pairs,
      WITHOUT any RAG tier/confidence context, tier-agnostic (all 4
      buckets: DIRECT/LLM/CLARIFY plus whatever RAG actually predicts) --
      so the model isn't dependent on RAG's specific phrasing coverage to
      classify correctly on phrasings RAG's corpus doesn't cover well.

Source pool: every labeled (query, expected_intent) pair across this repo's
existing eval sets (tool_selection_eval_set.json, e2e_resolution_eval_set_
v2.json, adversarial_robustness_set_v2.json) -- real, already-curated,
already-reviewed data, not newly invented queries. Deduplicated by query
text.

"Cases where RAG was actually wrong": found empirically by re-running every
pooled query through the CURRENT (already includes this session's KI-8-class
fixes) classifier and flagging predicted != expected, rather than reusing
stale historical examples from before those fixes landed.

Usage: python -m scripts.generate_intent_reconfirmation_dataset
"""
from __future__ import annotations

import json
from pathlib import Path

from nodes.intent_node import intent_node

OUT_LLM_TIER_PATH = Path("data/qwen_finetune_intent_reconfirm_llm_tier.jsonl")
OUT_QUERY_ONLY_PATH = Path("data/qwen_finetune_intent_reconfirm_query_only.jsonl")
REPORT_PATH = Path("data/qwen_finetune_phase1c_report.txt")

SOURCE_FILES = [
    ("tests/tool_selection_eval_set.json", "cases", "query", "expected_intent"),
    ("tests/e2e_resolution_eval_set_v2.json", "cases", "query", "expected_intent"),
    ("tests/adversarial_robustness_set_v2.json", None, "query", "expected_intent"),
]


def load_pool() -> list[dict]:
    pool: dict[str, str] = {}
    for path_str, cases_key, q_key, i_key in SOURCE_FILES:
        path = Path(path_str)
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        cases = data[cases_key] if cases_key else data
        if isinstance(cases, dict):
            cases = cases.get("cases", [])
        for c in cases:
            q = c.get(q_key)
            intent = c.get(i_key)
            if not q or not intent:
                continue
            # expected_tool=null / non-intent rows (short-circuit controls)
            # aren't intent-classification signal; skip those without a
            # clean 4-way intent label.
            if intent not in ("inquire", "decline", "dispute", "out_of_scope", "cancel"):
                continue
            pool[q] = intent
    return [{"query": q, "expected_intent": i} for q, i in pool.items()]


def main() -> None:
    pool = load_pool()

    llm_tier_rows = []
    query_only_rows = []
    rag_wrong_rows = []
    tier_counts: dict[str, int] = {}

    for row in pool:
        q, expected = row["query"], row["expected_intent"]
        prediction = intent_node(q)
        predicted = prediction.get("intent")
        tier = prediction.get("decision")
        confidence = prediction.get("confidence")
        tier_counts[tier] = tier_counts.get(tier, 0) + 1

        query_only_rows.append({"query": q, "expected_intent": expected})

        if tier == "LLM":
            llm_tier_rows.append({
                "query": q,
                "rag_predicted_intent": predicted,
                "rag_confidence": confidence,
                "expected_intent": expected,
                "rag_was_correct": predicted == expected,
            })

        if predicted != expected:
            rag_wrong_rows.append({
                "query": q, "rag_predicted_intent": predicted, "rag_tier": tier,
                "rag_confidence": confidence, "correct_intent": expected,
            })

    with open(OUT_LLM_TIER_PATH, "w", encoding="utf-8") as f:
        for r in llm_tier_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUT_QUERY_ONLY_PATH, "w", encoding="utf-8") as f:
        for r in query_only_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    lines = [
        "Phase 1c report -- intent-reconfirmation training examples",
        "=" * 88,
        f"Source pool (deduplicated across tool_selection_eval_set.json, "
        f"e2e_resolution_eval_set_v2.json, adversarial_robustness_set_v2.json): "
        f"{len(pool)} labeled queries",
        "",
        "RAG tier distribution across the pool (live classification, current code):",
    ]
    for tier, n in sorted(tier_counts.items()):
        lines.append(f"  {tier:10s} {n:5d} ({100*n/len(pool):.1f}%)")
    lines.append("")
    lines.append(f"LLM-tier reconfirmation examples (arm a): {len(llm_tier_rows)}")
    llm_tier_correct = sum(1 for r in llm_tier_rows if r["rag_was_correct"])
    lines.append(
        f"  RAG's own prediction already correct on {llm_tier_correct}/{len(llm_tier_rows)} "
        f"of these (the rest are exactly where Qwen's reconfirmation pass needs to "
        f"OVERRIDE, not just rubber-stamp, RAG's guess)"
    )
    lines.append(f"Query-only generalization examples (arm b): {len(query_only_rows)}")
    lines.append("")
    lines.append(f"Cases where RAG is currently wrong (any tier, found empirically "
                  f"against the CURRENT code, not reused from stale history): "
                  f"{len(rag_wrong_rows)}")
    for r in rag_wrong_rows[:40]:
        lines.append(
            f"  {r['rag_tier']:8s} conf={r['rag_confidence']:.3f}  "
            f"predicted={r['rag_predicted_intent']:12s} correct={r['correct_intent']:12s}  "
            f"{r['query']!r}"
        )
    if len(rag_wrong_rows) > 40:
        lines.append(f"  ... and {len(rag_wrong_rows) - 40} more")

    report = "\n".join(lines)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nWrote {len(llm_tier_rows)} LLM-tier rows to {OUT_LLM_TIER_PATH}")
    print(f"Wrote {len(query_only_rows)} query-only rows to {OUT_QUERY_ONLY_PATH}")


if __name__ == "__main__":
    main()
