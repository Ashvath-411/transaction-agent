"""
RAG intent classification eval (2a) — DETERMINISTIC, ZERO model calls.
Exercises rag/intent_classifier.py (BM25 + Chroma dense retrieval + RRF
fusion) alone via nodes.intent_node, against an independent held-out corpus
(tests/fixtures/intent_eval_corpus.json) disjoint from the classifier's own
training data (rag/intent_corpus.json).

Grades intent correctness AND confidence-tier correctness (DIRECT/LLM/CLARIFY,
per rag/intent_classifier.py's own HIGH_CONFIDENCE_THRESHOLD=0.90 /
LOW_CONFIDENCE_THRESHOLD=0.65 bands) — a case is "tier-consistent" if the
predicted intent matches AND the decision tier is DIRECT or LLM (both route to
the correct intent; only CLARIFY on a case that should have been actionable
counts as a routing miss, tracked separately from a straight intent miss).

Run full report:   python -m tests.test_intent_classification
Run quick subset:   python -m tests.test_intent_classification --quick
Pytest (per-case, red allowed on the full run since this reflects live RAG
accuracy on novel phrasing, not a hand-tuned floor -- see tests/reports/ for
the classified breakdown):
  pytest tests/test_intent_classification.py -q -m quick
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "intent_eval_corpus.json"


def _load_cases() -> list[dict]:
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return data["cases"]


def run_case(case: dict) -> dict:
    from nodes.intent_node import intent_node
    t0 = time.perf_counter()
    prediction = intent_node(case["query"])
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    predicted_intent = prediction.get("intent")
    tier = prediction.get("decision")
    intent_match = (predicted_intent == case["expected_intent"])
    # Actionable-tier match: predicted intent correct AND the classifier was
    # confident enough to act on it (DIRECT or LLM), not deflected to CLARIFY.
    actionable_match = intent_match and tier in ("DIRECT", "LLM")
    return {
        "id": case["id"],
        "query": case["query"],
        "style": case.get("style"),
        "quick": bool(case.get("quick", False)),
        "expected_intent": case["expected_intent"],
        "predicted_intent": predicted_intent,
        "tier": tier,
        "confidence": prediction.get("confidence"),
        "margin": prediction.get("margin"),
        "intent_match": intent_match,
        "actionable_match": actionable_match,
        "elapsed_ms": elapsed_ms,
        "passed": actionable_match,
        "note": case.get("note", ""),
    }


def run_all(quick_only: bool = False) -> tuple[list[dict], int, int]:
    from rag.warmup import warm_indexes
    warm_indexes()
    cases = _load_cases()
    if quick_only:
        cases = [c for c in cases if c.get("quick")]
    rows = [run_case(c) for c in cases]
    passed = sum(1 for r in rows if r["passed"])
    return rows, passed, len(rows)


_ALL_CASES = _load_cases()
_QUICK_CASES = [c for c in _ALL_CASES if c.get("quick")]


@pytest.mark.quick
@pytest.mark.parametrize("case", _QUICK_CASES, ids=[c["id"] for c in _QUICK_CASES])
def test_intent_classification_quick(case):
    row = run_case(case)
    assert row["passed"], (
        f"{case['id']}: query={case['query']!r} expected={row['expected_intent']} "
        f"got={row['predicted_intent']} tier={row['tier']} confidence={row['confidence']:.3f}"
    )


@pytest.mark.parametrize("case", _ALL_CASES, ids=[c["id"] for c in _ALL_CASES])
def test_intent_classification_full(case):
    row = run_case(case)
    assert row["passed"], (
        f"{case['id']}: query={case['query']!r} expected={row['expected_intent']} "
        f"got={row['predicted_intent']} tier={row['tier']} confidence={row['confidence']:.3f}"
    )


if __name__ == "__main__":
    import sys
    rows, passed, total = run_all(quick_only="--quick" in sys.argv)
    for r in rows:
        flag = "PASS" if r["passed"] else "FAIL"
        print(f"{flag}  [{r['expected_intent']:12s}->{str(r['predicted_intent']):12s} {r['tier']:8s}] "
              f"{r['id']}: {r['query'][:60]!r}")
    print(f"\n=== {passed}/{total} passed ===")
