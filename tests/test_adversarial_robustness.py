"""
Adversarial intent-robustness measurement (Part 3).

Runs the deterministic RAG classifier (classify_intent) over
tests/adversarial_robustness_set.json and reports:
  * overall + per-intent hit rate
  * a bucketed breakdown of every MISS, for root-cause analysis:
      - CLARIFY_ACTIONABLE : clear intent but scored < 0.70 -> brushed off
                             (corpus-coverage gap, OR needs conversational context)
      - WRONG_INTENT       : confidently routed to the wrong intent
      - FALSE_CONFIDENT     : genuinely-ambiguous fragment that got a confident
                             (non-CLARIFY) intent instead of CLARIFY

Hit definition:
  expected != 'clarify' : hit = (decision != CLARIFY) and (intent == expected)
  expected == 'clarify' : hit = (decision == CLARIFY)

Run:  python -m tests.test_adversarial_robustness   (prints full report)
      python -m pytest tests/test_adversarial_robustness.py -q   (regression guard)
"""
import json
import os
from collections import defaultdict

from rag.warmup import warm_indexes
from rag.intent_classifier import classify_intent

HERE = os.path.dirname(__file__)
SET_PATH = os.path.join(HERE, "adversarial_robustness_set.json")


def evaluate() -> dict:
    warm_indexes()
    data = json.load(open(SET_PATH))
    cases = data["cases"]

    rows = []
    for c in cases:
        p = classify_intent(c["query"])
        intent, decision, conf = p["intent"], p["decision"], p["confidence"]
        exp = c["expected_intent"]
        if exp == "clarify":
            hit = decision == "CLARIFY"
            bucket = None if hit else "FALSE_CONFIDENT"
        else:
            hit = decision != "CLARIFY" and intent == exp
            if hit:
                bucket = None
            elif decision == "CLARIFY":
                bucket = "CLARIFY_ACTIONABLE"
            else:
                bucket = "WRONG_INTENT"
        rows.append({
            "query": c["query"], "expected": exp, "intent": intent,
            "decision": decision, "conf": conf, "hit": hit,
            "bucket": bucket, "context": c.get("context", False),
        })
    return {"rows": rows}


def report(result: dict) -> str:
    rows = result["rows"]
    out = []
    n = len(rows)
    hits = sum(r["hit"] for r in rows)
    out.append("=" * 72)
    out.append("ADVERSARIAL INTENT-ROBUSTNESS — CLASSIFIER BASELINE")
    out.append("=" * 72)
    out.append(f"Overall hit rate: {hits}/{n} = {hits/n:.1%}")
    out.append("")

    per = defaultdict(lambda: [0, 0])
    for r in rows:
        per[r["expected"]][0] += r["hit"]
        per[r["expected"]][1] += 1
    out.append("Per expected-intent:")
    for k in ("inquire", "decline", "dispute", "clarify"):
        if k in per:
            h, t = per[k]
            out.append(f"  {k:9} {h}/{t} = {h/t:.1%}")
    out.append("")

    buckets = defaultdict(list)
    for r in rows:
        if r["bucket"]:
            buckets[r["bucket"]].append(r)
    out.append("MISS breakdown by root-cause bucket:")
    total_miss = n - hits
    for b in ("CLARIFY_ACTIONABLE", "WRONG_INTENT", "FALSE_CONFIDENT"):
        rs = buckets.get(b, [])
        pct = f"{len(rs)/total_miss:.0%}" if total_miss else "0%"
        out.append(f"  {b:20} {len(rs):2}  ({pct} of misses)")
    out.append("")

    ctx_misses = [r for r in rows if not r["hit"] and r["context"]]
    out.append(f"  of which flagged context-resolvable: {len(ctx_misses)}")
    out.append("")

    out.append("MISS detail:")
    for r in rows:
        if not r["hit"]:
            ctx = " [ctx]" if r["context"] else ""
            out.append(
                f"  {r['bucket']:20} {r['query']!r:30} exp={r['expected']:9} "
                f"got={r['intent']:12} {r['decision']:8} conf={r['conf']:.2f}{ctx}"
            )
    out.append("")
    out.append("HIT detail (for reference):")
    for r in rows:
        if r["hit"]:
            out.append(
                f"  {'OK':20} {r['query']!r:30} exp={r['expected']:9} "
                f"got={r['intent']:12} {r['decision']:8} conf={r['conf']:.2f}"
            )
    return "\n".join(out)


def test_adversarial_robustness_floor():
    """Near-corpus regression guard. This set overlaps corpus phrasing, so it
    reads high (~0.93 after the Part-B expansion, down from 0.97 pre-expansion
    because the larger corpus adds competing neighbours). The FULLY-disjoint
    generalization number lives in test_adversarial_robustness_v2.py (~0.82).
    Floors below the achieved figure to absorb embedding nondeterminism."""
    rows = evaluate()["rows"]
    n = len(rows)
    hits = sum(r["hit"] for r in rows)
    assert hits / n >= 0.88, f"overall robustness {hits}/{n} regressed below 0.88"

    from collections import defaultdict
    per = defaultdict(lambda: [0, 0])
    for r in rows:
        per[r["expected"]][0] += r["hit"]
        per[r["expected"]][1] += 1
    for intent in ("inquire", "decline", "dispute"):
        h, t = per[intent]
        assert h / t >= 0.86, f"{intent} robustness {h}/{t} regressed below 0.86"


if __name__ == "__main__":
    res = evaluate()
    text = report(res)
    print(text)
    with open(os.path.join(HERE, "adversarial_robustness_report.txt"), "w") as f:
        f.write(text + "\n")
