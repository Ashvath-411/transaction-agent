"""
End-to-end resolution eval — measures, for the deterministic PRE-PIPELINE
stage only (rag/intent_classifier.classify_intent via nodes.intent_node, then
extractors.fast_param_extractor.run_layered_extraction_traced via the same
code path nodes.parameter_node uses), what fraction of real queries resolve
with ZERO live model calls.

Bucket assignment, mirroring agents.pipeline.run_pre_pipeline's own logic:
  - intent_node(query)["decision"] == "CLARIFY"  -> "needs_clarify"
    (pipeline short-circuits here; never reaches parameter extraction)
  - otherwise, run_layered_extraction_traced(query, intent) returns a
    TransactionFilters (non-None)                -> "rag_only"
  - otherwise (fast path returned None, would defer to Gemini) -> "needs_gemini_params"

This measures ROUTING only, not value-correctness — a case can be "rag_only"
and still extract a wrong value (see KI-1 in KNOWN_ISSUES.md). It also does
NOT call the live Gemini extractor for needs_gemini_params cases: the whole
point is the routing decision (did the fast path defer or not), which
run_layered_extraction_traced answers deterministically without ever
reaching extractors.parameter_extractor.extract_parameters. Zero model
calls anywhere in this harness.

Run report:  python -m tests.test_e2e_resolution
Pytest:      pytest tests/test_e2e_resolution.py -q   (measurement only, no
             pass/fail gate is asserted -- see test_e2e_resolution_runs for
             what IS asserted)
"""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict

HERE = os.path.dirname(__file__)
EVAL_SET = os.path.join(HERE, "e2e_resolution_eval_set.json")

BUCKETS = ("rag_only", "needs_gemini_params", "needs_clarify")


def measure_case(query: str) -> dict:
    from nodes.intent_node import intent_node
    from extractors.fast_param_extractor import run_layered_extraction_traced

    prediction = intent_node(query)
    decision = prediction.get("decision")
    row = {
        "query": query,
        "actual_intent": prediction.get("intent"),
        "confidence": prediction.get("confidence"),
        "margin": prediction.get("margin"),
        "tier": decision,
        "fast_trace": None,
    }
    if decision == "CLARIFY":
        row["actual_bucket"] = "needs_clarify"
        return row

    intent = prediction.get("intent")
    filters, fast_trace = run_layered_extraction_traced(query=query, intent=intent)
    row["fast_trace"] = fast_trace
    row["actual_bucket"] = "rag_only" if filters is not None else "needs_gemini_params"
    return row


def run_all(verbose: bool = True) -> dict:
    data = json.loads(open(EVAL_SET, encoding="utf-8").read())
    cases = [c for c in data["cases"] if not c["fragment"]]

    rows = []
    for c in cases:
        m = measure_case(c["query"])
        m["expected_bucket"] = c["resolution_expected"]
        m["expected_intent"] = c["expected_intent"]
        m["sources"] = c["sources"]
        m["case_note"] = c["note"]
        m["match"] = (m["actual_bucket"] == c["resolution_expected"])
        rows.append(m)

    total = len(rows)
    actual_counts = Counter(r["actual_bucket"] for r in rows)
    expected_counts = Counter(r["expected_bucket"] for r in rows)
    matches = sum(1 for r in rows if r["match"])

    if verbose:
        _print_report(rows, total, actual_counts, expected_counts, matches)

    return {
        "rows": rows, "total": total,
        "actual_counts": actual_counts, "expected_counts": expected_counts,
        "matches": matches,
    }


def _pct(n, total):
    return f"{n}/{total} ({100*n/total:.1f}%)" if total else "0/0"


def _print_report(rows, total, actual_counts, expected_counts, matches):
    print("=" * 100)
    print(f"E2E RESOLUTION EVAL — {total} scorable single-turn cases")
    print("=" * 100)

    print("\n--- Summary table: actual vs expected ---")
    print(f"{'bucket':22s} {'expected':18s} {'actual':18s}")
    for b in BUCKETS:
        print(f"{b:22s} {_pct(expected_counts[b], total):18s} {_pct(actual_counts[b], total):18s}")

    print(f"\nOverall match rate (actual bucket == expected bucket): {_pct(matches, total)}")
    print(f"Zero-model-call resolution rate (actual rag_only / total): {_pct(actual_counts['rag_only'], total)}")
    print(f"Zero-model-call resolution rate TARGET (expected rag_only / total): {_pct(expected_counts['rag_only'], total)}")

    print("\n--- Mismatches (actual != expected) ---")
    mismatches = [r for r in rows if not r["match"]]
    print(f"{len(mismatches)} mismatches\n")
    for r in mismatches:
        print(f"  QUERY: {r['query']!r}")
        print(f"    expected={r['expected_bucket']!r} (intent={r['expected_intent']!r})  "
              f"actual={r['actual_bucket']!r} (intent={r['actual_intent']!r})")
        print(f"    intent tier={r['tier']!r} confidence={r['confidence']:.4f} margin={r['margin']:.4f}")
        if r["fast_trace"] is not None:
            print(f"    fast_trace.reason={r['fast_trace'].get('reason')!r}")
            print(f"    fast_trace.layer1={r['fast_trace'].get('layer1')!r}")
            print(f"    fast_trace.layer2={r['fast_trace'].get('layer2')!r}")
        print(f"    note: {r['case_note']}")
        print()


def test_e2e_resolution_runs():
    """Measurement-only gate: the harness must run cleanly end to end and
    produce a row for every scorable case. No pass/fail bar on the bucket
    distribution itself — this is a baseline measurement, not a regression
    gate (see the task this was built for: 'do NOT fix anything')."""
    from rag.warmup import warm_indexes
    warm_indexes()
    result = run_all(verbose=False)
    assert result["total"] > 0
    assert result["total"] == len(result["rows"])
    for r in result["rows"]:
        assert r["actual_bucket"] in BUCKETS


if __name__ == "__main__":
    import contextlib
    import io

    from rag.warmup import warm_indexes
    warm_indexes()

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run_all(verbose=True)
    text = buf.getvalue()
    print(text)

    report_path = os.path.join(HERE, "e2e_resolution_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"\nReport written to: {report_path}")
