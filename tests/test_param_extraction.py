"""
Parameter extraction eval (2b) — exercises extractors/fast_param_extractor.py
(Layer 1 regex, Layer 2 embeddings, Layer 3 DistilBERT span extractor) plus
the Sarvam model-fallback path, via nodes.parameter_node (the exact same
entry point agents/pipeline.py uses), against tests/fixtures/param_extraction_corpus.json.

Each case is labeled `target_layer` (layer1/layer2/layer3/model_fallback) —
the case AUTHOR's design intent for which layer should resolve it. The
ACTUAL resolving layer is measured independently via nodes.parameter_node's
`trace` parameter (trace["source"] is "fast" for Layer 1/2/3, or
"{backend}_partial"/"{backend}" for a model-fallback call, where {backend}
is whatever MODEL_BACKEND actually is -- see
extractors/parameter_extractor.py::get_active_backend) and reported
alongside, so a mismatch between intended and actual layer is itself a
finding, not silently hidden.

NOTE on Layer 3: this migrated repo does not ship a trained span-extractor
model (data/span_extractor_model is absent — see DECISIONS.md) — Layer 3
always reports itself unavailable and falls through. Every `target_layer:
"layer3"` case will currently resolve via Layer 1/2 (if they happen to also
catch it) or model_fallback, never via a real Layer 3 hit; this is EXPECTED
and is exactly the gap this suite is designed to surface, not a test bug.

Some cases require a live Sarvam call (target_layer=model_fallback, or any
case where Layer 1/2/3 leave residue) — this suite is NOT zero-model-call
like 2a. Cases are graded on FIELD-LEVEL correctness of the resulting
TransactionFilters against expected_filters (dates/merchants/categories/
amounts/negation/multi-clause each scored, so failures are attributable to a
specific field type, not just "extraction failed somewhere").

IMPORTANT — what the detailed breakdown below can and cannot tell you:
`trace["source"]` only ever reports "fast" (Layers 1/2/3 collectively) or
the model-fallback backend name/mode. It does NOT currently distinguish
which of Layer 1, 2, or 3 individually resolved a given field. So the
by-target-layer breakdown below is intent-vs-outcome (did the case the
author expected Layer N to handle actually resolve fast or fall back), NOT
a true "% resolved by Layer 1 / by Layer 2 / by Layer 3" split. Getting
that finer split would require tagging which layer fired inside
extractors/fast_param_extractor.py (or wherever `trace` is populated) —
not a change made here.

Run full report:            python -m tests.test_param_extraction
Run quick subset:           python -m tests.test_param_extraction --quick
Run + print full breakdown: python -m tests.test_param_extraction --detailed
Run + dump JSON to disk:    python -m tests.test_param_extraction --json
  (writes tests/param_extraction_detailed_report.json — raw per-case rows
  plus every aggregate table, for pulling exact numbers into a report)
Pytest (offline well-formedness only — the live run is opt-in):
  pytest tests/test_param_extraction.py -q
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
import statistics
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "param_extraction_corpus.json"


def _load_cases() -> list[dict]:
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return data["cases"]


# ---------------------------------------------------------------------------
# Date-placeholder resolution (same convention as 2c / test_full_pipeline_eval.py)
# ---------------------------------------------------------------------------

def _quarter_start(d: date) -> date:
    q0 = (d.month - 1) // 3
    return date(d.year, q0 * 3 + 1, 1)


def _resolve_placeholder(value: Any) -> Any:
    """Resolves every date placeholder token against date.today(), mirroring
    extractors/fast_param_extractor.py's own relative-date functions exactly
    (this_week/last_week/this_month/last_month/this_quarter/last_quarter/
    this_year/last_year) so a placeholder always matches what the real
    pipeline would compute for the same phrase."""
    from dateutil.relativedelta import relativedelta

    today = date.today()
    if isinstance(value, str):
        if value == "__TODAY__":
            return today.isoformat()
        if value == "__YESTERDAY__":
            return (today - timedelta(days=1)).isoformat()
        if value == "__THIS_WEEK_START__":
            return (today - timedelta(days=today.weekday())).isoformat()
        if value == "__LAST_WEEK_START__":
            return (today - timedelta(days=7)).isoformat()
        if value == "__LAST_WEEK_END__":
            return (today - timedelta(days=1)).isoformat()
        if value == "__THIS_MONTH_START__":
            return today.replace(day=1).isoformat()
        if value == "__LAST_MONTH_START__":
            last_prev = today.replace(day=1) - timedelta(days=1)
            return last_prev.replace(day=1).isoformat()
        if value == "__LAST_MONTH_END__":
            return (today.replace(day=1) - timedelta(days=1)).isoformat()
        if value == "__LAST_MONTH_15__":
            last_prev = today.replace(day=1) - timedelta(days=1)
            return last_prev.replace(day=15).isoformat()
        if value == "__THIS_QUARTER_START__":
            return _quarter_start(today).isoformat()
        if value == "__LAST_QUARTER_START__":
            last_prev = _quarter_start(today) - timedelta(days=1)
            return _quarter_start(last_prev).isoformat()
        if value == "__LAST_QUARTER_END__":
            return (_quarter_start(today) - timedelta(days=1)).isoformat()
        if value == "__THIS_YEAR_START__":
            return today.replace(month=1, day=1).isoformat()
        if value == "__LAST_YEAR_START__":
            return date(today.year - 1, 1, 1).isoformat()
        if value == "__LAST_YEAR_END__":
            return date(today.year - 1, 12, 31).isoformat()
        if value.startswith("__TODAY_MINUS_") and value.endswith("_YEARS__"):
            n = int(value[len("__TODAY_MINUS_"):-len("_YEARS__")])
            return (today - relativedelta(years=n)).isoformat()
        if value.startswith("__TODAY_MINUS_") and value.endswith("_MONTHS__"):
            n = int(value[len("__TODAY_MINUS_"):-len("_MONTHS__")])
            return (today - relativedelta(months=n)).isoformat()
        if value.startswith("__TODAY_MINUS_") and value.endswith("__"):
            n = int(value[len("__TODAY_MINUS_"):-2])
            return (today - timedelta(days=n)).isoformat()
        return value
    if isinstance(value, dict):
        return {k: _resolve_placeholder(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_placeholder(v) for v in value]
    return value


# ---------------------------------------------------------------------------
# Grading — per FIELD TYPE, so failures are attributable (dates/merchants/
# categories/amounts/transaction_type/decline_type/negation/multi_clause).
# ---------------------------------------------------------------------------

FIELD_TO_TYPE = {
    "start_date": "dates", "end_date": "dates",
    "merchant": "merchants", "merchants": "merchants",
    "category": "categories",
    "min_amount": "amounts", "max_amount": "amounts",
    "transaction_type": "transaction_type",
    "decline_type": "decline_type",
    "exclude_merchants": "negation", "exclude_categories": "negation",
    "clauses": "multi_clause",
}


def _norm(s):
    return str(s).strip().lower()


def _merchant_match(actual, expected):
    a, e = _norm(actual), _norm(expected)
    return a == e or a in e or e in a


def _clauses_match(exp_clauses: list[dict], act_clauses) -> bool:
    if not isinstance(act_clauses, list) or len(act_clauses) != len(exp_clauses):
        return False
    remaining = list(act_clauses)
    for ec in exp_clauses:
        hit = None
        for ac in remaining:
            ac_d = asdict(ac) if not isinstance(ac, dict) else ac
            if ec.get("merchant") and not _merchant_match(ac_d.get("merchant") or "", ec["merchant"]):
                continue
            ok = True
            for f in ("start_date", "end_date"):
                if ec.get(f) is not None and ac_d.get(f) != ec[f]:
                    ok = False
            for f in ("min_amount", "max_amount"):
                if ec.get(f) is not None:
                    try:
                        if float(ac_d.get(f)) != float(ec[f]):
                            ok = False
                    except (TypeError, ValueError):
                        ok = False
            if ok:
                hit = ac
                break
        if hit is None:
            return False
        remaining.remove(hit)
    return True


def grade_fields(expected: dict, filters) -> dict[str, dict]:
    """Returns {field: {"exp":..., "act":..., "ok": bool, "field_type": ...}}
    for every field named in `expected` (fields NOT in expected are assumed
    to be correctly absent and are not scored — same convention as 2c)."""
    detail: dict[str, dict] = {}
    for field, exp in expected.items():
        act = getattr(filters, field, None)
        field_type = FIELD_TO_TYPE.get(field, field)
        if field == "clauses":
            ok = _clauses_match(exp, act)
        elif field in ("merchants", "category", "exclude_merchants", "exclude_categories"):
            if exp is None:
                ok = act in (None, [])
            elif field == "category" or field == "exclude_categories":
                ok = isinstance(act, list) and {_norm(x) for x in exp} == {_norm(x) for x in (act or [])}
            else:  # merchants / exclude_merchants
                ok = (
                    isinstance(act, list)
                    and len(act) == len(exp)
                    and all(any(_merchant_match(a, e) for a in act) for e in exp)
                )
        elif field == "merchant":
            ok = act is not None and _merchant_match(act, exp)
        elif field in ("min_amount", "max_amount"):
            try:
                ok = act is not None and float(act) == float(exp)
            except (TypeError, ValueError):
                ok = False
        else:  # dates, transaction_type, decline_type -- exact string match
            ok = act is not None and _norm(act) == _norm(exp)
        detail[field] = {"exp": exp, "act": act, "ok": ok, "field_type": field_type}
    return detail


def run_case(case: dict) -> dict:
    from nodes.parameter_node import parameter_node

    expected = _resolve_placeholder(case.get("expected_filters", {}))
    trace: dict = {}
    t0 = time.perf_counter()
    error = None
    filters = None
    try:
        filters = parameter_node(query=case["query"], intent=case["intent"], trace=trace)
    except Exception as e:
        error = f"{e.__class__.__name__}: {e}"
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    if error is not None:
        return {
            "id": case["id"], "query": case["query"], "intent": case["intent"],
            "target_layer": case.get("target_layer"), "field_focus": case.get("field_focus", []),
            "quick": bool(case.get("quick", False)), "note": case.get("note", ""),
            "actual_source": None, "elapsed_ms": elapsed_ms,
            "field_detail": {}, "passed": False, "error": error,
        }

    field_detail = grade_fields(expected, filters)
    passed = all(d["ok"] for d in field_detail.values())
    actual_source = trace.get("source")  # "fast" | "gemini_partial" | "gemini"

    return {
        "id": case["id"],
        "query": case["query"],
        "intent": case["intent"],
        "target_layer": case.get("target_layer"),
        "field_focus": case.get("field_focus", []),
        "quick": bool(case.get("quick", False)),
        "note": case.get("note", ""),
        "actual_source": actual_source,
        "layer_match": (
            (actual_source == "fast" and case.get("target_layer") in ("layer1", "layer2", "layer3"))
            or (
                actual_source not in (None, "fast")
                and case.get("target_layer") == "model_fallback"
            )
        ),
        "elapsed_ms": elapsed_ms,
        "field_detail": field_detail,
        "expected_filters": expected,
        "actual_filters": asdict(filters) if filters is not None else None,
        "passed": passed,
        "error": None,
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


def test_param_extraction_corpus_wellformed():
    cases = _load_cases()
    assert len(cases) >= 100
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids))
    for c in cases:
        assert set(c) >= {"id", "query", "intent", "expected_filters", "target_layer"}
        assert c["intent"] in ("inquire", "decline", "dispute")
        assert c["target_layer"] in ("layer1", "layer2", "layer3", "model_fallback")


_ALL_CASES = _load_cases()
_QUICK_CASES = [c for c in _ALL_CASES if c.get("quick")]


@pytest.mark.quick
@pytest.mark.parametrize("case", _QUICK_CASES, ids=[c["id"] for c in _QUICK_CASES])
def test_param_extraction_quick(case):
    row = run_case(case)
    assert row["passed"], f"{case['id']}: {case['query']!r} -> {row['field_detail']} (error={row['error']})"


@pytest.mark.parametrize("case", _ALL_CASES, ids=[c["id"] for c in _ALL_CASES])
def test_param_extraction_full(case):
    row = run_case(case)
    assert row["passed"], f"{case['id']}: {case['query']!r} -> {row['field_detail']} (error={row['error']})"


# ---------------------------------------------------------------------------
# Aggregate reporting — rolls the already-collected per-case data (field
# detail, elapsed_ms, actual_source, target_layer) into the breakdowns the
# report needs. Pure aggregation over `rows`; does not touch the extraction
# pipeline and does not change what's measured per case.
# ---------------------------------------------------------------------------

def aggregate_by_field_type(rows: list[dict]) -> dict[str, dict]:
    """Accuracy per field_type (dates/merchants/categories/amounts/
    transaction_type/decline_type/negation/multi_clause), pooled across
    every scored field in every case — not just whole-case pass/fail."""
    stats: dict[str, dict] = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in rows:
        for _field, detail in r["field_detail"].items():
            ft = detail["field_type"]
            stats[ft]["total"] += 1
            if detail["ok"]:
                stats[ft]["correct"] += 1
    out = {}
    for ft, s in stats.items():
        out[ft] = {
            "correct": s["correct"],
            "total": s["total"],
            "accuracy": round(100 * s["correct"] / s["total"], 2) if s["total"] else None,
        }
    return out


def aggregate_by_source(rows: list[dict]) -> dict[str, Any]:
    """Breakdown by actual_source ('fast' = Layers 1-3 collectively resolved
    it with no model call, or the model-fallback backend name/mode, e.g.
    'gemini', 'gemini_partial', 'sarvam', 'sarvam_partial'). Does NOT
    distinguish which of Layer 1/2/3 resolved a 'fast' case — see module
    docstring."""
    stats: dict[str, dict] = defaultdict(lambda: {"correct": 0, "total": 0})
    errors = 0
    total = len(rows)
    for r in rows:
        if r["error"] is not None:
            errors += 1
            src = "ERROR"
        else:
            src = r["actual_source"] or "unknown"
        stats[src]["total"] += 1
        if r["passed"]:
            stats[src]["correct"] += 1
    out: dict[str, Any] = {}
    for src, s in stats.items():
        out[src] = {
            "correct": s["correct"],
            "total": s["total"],
            "pct_of_all_cases": round(100 * s["total"] / total, 2) if total else None,
            "accuracy_within_source": round(100 * s["correct"] / s["total"], 2) if s["total"] else None,
        }
    out["_error_count"] = errors
    return out


def aggregate_by_target_layer(rows: list[dict]) -> dict[str, dict]:
    """Cross-tab of the case AUTHOR's intended layer (target_layer) against
    what actually resolved it (fast vs. model fallback) and whether the case
    passed. This is the closest available proxy for '% resolved by Layer 1/
    2/3 as designed' — it is NOT a true per-layer (1 vs 2 vs 3) split, since
    actual_source only reports 'fast' collectively. Read resolved_fast /
    resolved_via_fallback as intent-vs-outcome, not literal Layer 1/2/3
    attribution."""
    stats: dict[str, dict] = defaultdict(lambda: {
        "total": 0, "passed": 0, "resolved_fast": 0, "resolved_via_fallback": 0, "errored": 0,
    })
    for r in rows:
        tl = r["target_layer"] or "unlabeled"
        s = stats[tl]
        s["total"] += 1
        if r["passed"]:
            s["passed"] += 1
        if r["error"] is not None:
            s["errored"] += 1
        elif r["actual_source"] == "fast":
            s["resolved_fast"] += 1
        elif r["actual_source"] is not None:
            s["resolved_via_fallback"] += 1
    out = {}
    for tl, s in stats.items():
        out[tl] = {
            **s,
            "pass_rate": round(100 * s["passed"] / s["total"], 2) if s["total"] else None,
        }
    return out


def aggregate_latency(rows: list[dict]) -> dict[str, Any]:
    """Latency (elapsed_ms) overall and split by actual_source, since a
    fast-path case and a live model-fallback call have very different cost
    profiles and averaging them together hides that."""

    def _stats(values: list[float]) -> dict:
        if not values:
            return {"n": 0, "mean_ms": None, "median_ms": None, "p95_ms": None, "min_ms": None, "max_ms": None}
        values_sorted = sorted(values)
        p95_idx = min(len(values_sorted) - 1, int(round(0.95 * (len(values_sorted) - 1))))
        return {
            "n": len(values),
            "mean_ms": round(statistics.mean(values), 2),
            "median_ms": round(statistics.median(values), 2),
            "p95_ms": round(values_sorted[p95_idx], 2),
            "min_ms": round(min(values), 2),
            "max_ms": round(max(values), 2),
        }

    by_source: dict[str, list[float]] = defaultdict(list)
    all_values: list[float] = []
    for r in rows:
        if r["error"] is not None:
            continue
        by_source[r["actual_source"] or "unknown"].append(r["elapsed_ms"])
        all_values.append(r["elapsed_ms"])

    return {
        "overall": _stats(all_values),
        "by_source": {src: _stats(vals) for src, vals in by_source.items()},
    }


def aggregate_failures(rows: list[dict]) -> dict[str, Any]:
    """Failure breakdown by field_type, plus the actual failing cases (id,
    query, which fields broke, error if any) so a specific fix target can be
    picked, not just a bare failure count."""
    by_field_type: dict[str, int] = defaultdict(int)
    failing_cases = []
    for r in rows:
        if r["passed"]:
            continue
        bad_fields = [
            {"field": f, "field_type": d["field_type"], "expected": d["exp"], "actual": d["act"]}
            for f, d in r["field_detail"].items() if not d["ok"]
        ]
        for bf in bad_fields:
            by_field_type[bf["field_type"]] += 1
        failing_cases.append({
            "id": r["id"],
            "query": r["query"],
            "target_layer": r["target_layer"],
            "actual_source": r["actual_source"],
            "bad_fields": bad_fields,
            "error": r["error"],
        })
    return {
        "count": len(failing_cases),
        "by_field_type": dict(by_field_type),
        "cases": failing_cases,
    }


def build_detailed_report(rows: list[dict]) -> dict[str, Any]:
    passed = sum(1 for r in rows if r["passed"])
    total = len(rows)
    return {
        "overall": {
            "passed": passed,
            "total": total,
            "accuracy": round(100 * passed / total, 2) if total else None,
        },
        "by_field_type": aggregate_by_field_type(rows),
        "by_source": aggregate_by_source(rows),
        "by_target_layer": aggregate_by_target_layer(rows),
        "latency": aggregate_latency(rows),
        "failures": aggregate_failures(rows),
    }


def print_detailed_report(report: dict[str, Any]) -> None:
    o = report["overall"]
    print(f"\n=== OVERALL: {o['passed']}/{o['total']} passed ({o['accuracy']}%) ===")

    print("\n--- Accuracy by field type ---")
    for ft, s in sorted(report["by_field_type"].items(), key=lambda kv: -kv[1]["total"]):
        print(f"  {ft:16s} {s['correct']:>4d}/{s['total']:<4d}  {s['accuracy']}%")

    print("\n--- Resolution source (fast path vs model fallback) ---")
    for src, s in report["by_source"].items():
        if src == "_error_count":
            continue
        print(
            f"  {src:20s} {s['total']:>4d} cases ({s['pct_of_all_cases']}% of all)"
            f"  -- {s['correct']}/{s['total']} correct ({s['accuracy_within_source']}%)"
        )
    if report["by_source"].get("_error_count"):
        print(f"  ERRORS: {report['by_source']['_error_count']} case(s) raised an exception")

    print("\n--- Target layer (design intent) vs actual outcome ---")
    print("  NOTE: 'resolved_fast' covers Layers 1-3 collectively -- the current")
    print("  trace does not distinguish which of the three fired. See module docstring.")
    for tl, s in report["by_target_layer"].items():
        print(
            f"  {tl:16s} total={s['total']:<4d} pass_rate={s['pass_rate']}%  "
            f"fast={s['resolved_fast']}  fallback={s['resolved_via_fallback']}  errored={s['errored']}"
        )

    print("\n--- Latency (ms) ---")
    lat = report["latency"]["overall"]
    print(
        f"  overall: n={lat['n']}  mean={lat['mean_ms']}  median={lat['median_ms']}  "
        f"p95={lat['p95_ms']}  min={lat['min_ms']}  max={lat['max_ms']}"
    )
    for src, s in report["latency"]["by_source"].items():
        print(f"  {src:20s} n={s['n']:<4d} mean={s['mean_ms']}  median={s['median_ms']}  p95={s['p95_ms']}")

    print("\n--- Failures by field type ---")
    for ft, count in sorted(report["failures"]["by_field_type"].items(), key=lambda kv: -kv[1]):
        print(f"  {ft:16s} {count}")

    print(f"\n--- {report['failures']['count']} failing case(s) ---")
    for c in report["failures"]["cases"]:
        print(f"  [{c['target_layer']}->{c['actual_source']}] {c['id']}: {c['query'][:70]!r}")
        if c["error"]:
            print(f"      ERROR: {c['error']}")
        else:
            for bf in c["bad_fields"]:
                print(f"      {bf['field']} ({bf['field_type']}): expected={bf['expected']!r} actual={bf['actual']!r}")


if __name__ == "__main__":
    import sys

    rows, passed, total = run_all(quick_only="--quick" in sys.argv)

    if "--detailed" in sys.argv or "--json" in sys.argv:
        report = build_detailed_report(rows)
        if "--json" in sys.argv:
            out_path = ROOT / "tests" / "param_extraction_detailed_report.json"
            out_path.write_text(json.dumps({"rows": rows, "report": report}, indent=2, default=str))
            print(f"Wrote detailed report to {out_path}")
        if "--detailed" in sys.argv:
            print_detailed_report(report)
    else:
        for r in rows:
            flag = "PASS" if r["passed"] else "FAIL"
            print(f"{flag}  [{str(r['target_layer']):14s}->{str(r['actual_source']):10s}] {r['id']}: {r['query'][:60]!r}")
            if not r["passed"]:
                bad = {k: v for k, v in r["field_detail"].items() if not v["ok"]}
                print(f"      {bad or r['error']}")
        print(f"\n=== {passed}/{total} passed ===")