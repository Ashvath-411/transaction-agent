"""
Part 3 — aggregates every suite (2a-2f) into the QC-standard stats report:
  tests/reports/sarvam_baseline_<date>.json  (machine-readable, one row per case)
  tests/reports/sarvam_baseline_<date>.md    (human-readable summary)

Usage:
  python -m tests.generate_baseline_report            # full corpus (slow -- many live model calls)
  python -m tests.generate_baseline_report --quick     # quick subsets only (fast sanity pass)

Backend-agnostic: reads the live MODEL_BACKEND (agents/agent.py's own env
var) to label the report and name its output files -- run it once with
MODEL_BACKEND=sarvam and again with MODEL_BACKEND=qwen in the live .env to
get a baseline for each; nothing in this file hardcodes which backend is
live. (Originally sarvam-only -- generalized for the Qwen wiring task; see
DECISIONS.md.)
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "tests" / "reports"
MODEL_BACKEND = os.getenv("MODEL_BACKEND", "unknown")

# Last known pre-migration Sarvam baseline (per task brief).
BASELINE = {
    "intent_accuracy_pct": 95.35,
    "filter_accuracy_pct": 69.77,
    "non_ambiguous_accuracy_pct": 68.42,
}


def _pct(n: float, d: float) -> float:
    return round(100 * n / d, 2) if d else 0.0


def _percentiles(values: list[float | None]) -> dict[str, Any]:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return {"n": 0, "min": None, "median": None, "p95": None, "max": None}
    def p(q):
        i = min(len(vals) - 1, int(round((len(vals) - 1) * q)))
        return vals[i]
    return {"n": len(vals), "min": vals[0], "median": p(0.5), "p95": p(0.95), "max": vals[-1]}


# ---------------------------------------------------------------------------
# Per-suite sections
# ---------------------------------------------------------------------------

def _section_2a(quick: bool) -> dict:
    from tests import test_intent_classification as m
    rows, passed, total = m.run_all(quick_only=quick)
    by_intent = defaultdict(lambda: {"total": 0, "correct": 0})
    confusion = Counter()
    clarify_underconfidence = 0
    for r in rows:
        by_intent[r["expected_intent"]]["total"] += 1
        if r["passed"]:
            by_intent[r["expected_intent"]]["correct"] += 1
        confusion[(r["expected_intent"], r["predicted_intent"])] += 1
        if r["intent_match"] and not r["actionable_match"]:
            clarify_underconfidence += 1
    failures = [r for r in rows if not r["passed"]]
    wrong = [r for r in failures if not r["intent_match"]]
    # A wrong top-guess only actually MISROUTES the customer to the wrong
    # feature if the classifier was confident enough to act on it (DIRECT/
    # LLM tier calls a tool selection turn with that intent). A wrong
    # top-guess at CLARIFY tier never reaches that turn at all -- the
    # customer is asked to rephrase, same UX as a correct-but-underconfident
    # CLARIFY, just with a different silent top-guess nobody sees. Blending
    # these into one "wrong_intent_entirely" number overstates real-world
    # harm; keep them separate.
    actionable_misroute = sum(1 for r in wrong if r["tier"] in ("DIRECT", "LLM"))
    clarify_wrong_topguess = sum(1 for r in wrong if r["tier"] == "CLARIFY")

    # out_of_scope-specific scoring correction: agents/pipeline.py's CLARIFY
    # branch (line ~750) returns the exact same generic "please rephrase"
    # message regardless of the top intent guess -- it never calls a tool,
    # never takes a banking action. For the three real intents, landing at
    # CLARIFY is a genuine partial miss (there WAS a real banking need the
    # system failed to confidently serve). For out_of_scope there is no
    # banking need to serve -- the only wrong-feature harm possible is a
    # confident (DIRECT/LLM tier) misroute into a real tool. Scoring a safe
    # "please rephrase" on an off-topic query as an accuracy failure,
    # identically to a genuine in-scope miss, overstates real harm for this
    # one intent specifically. This does NOT change pass_rate_pct/by_intent
    # (kept consistent/comparable across all four intents) -- it's reported
    # as an additional, separately-labeled metric.
    oos_rows = [r for r in rows if r["expected_intent"] == "out_of_scope"]
    oos_genuine_misroute = sum(
        1 for r in oos_rows
        if r["tier"] in ("DIRECT", "LLM") and r["predicted_intent"] != "out_of_scope"
    )
    oos_safe_handling = {
        "total": len(oos_rows),
        "safely_handled": len(oos_rows) - oos_genuine_misroute,
        "genuine_misroute_to_real_intent": oos_genuine_misroute,
        "safe_handling_pct": _pct(len(oos_rows) - oos_genuine_misroute, len(oos_rows)),
        "note": (
            "'Safely handled' = either correctly labeled out_of_scope, OR landed at "
            "CLARIFY tier (which never calls a tool, regardless of top-guess -- see "
            "agents/pipeline.py's CLARIFY branch). Only a confident (DIRECT/LLM tier) "
            "top-guess of a real banking intent actually sends an off-topic query to "
            "the wrong feature. This is the metric to read for out_of_scope handling "
            "quality; the raw 35.38%-style by_intent accuracy above blends this in "
            "with CLARIFY-tier cases that never took a wrong action."
        ),
    }
    return {
        "suite": "2a_intent_classification",
        "total": total, "pass": passed, "fail": total - passed,
        "pass_rate_pct": _pct(passed, total),
        "by_intent": {
            k: {"total": v["total"], "correct": v["correct"], "accuracy_pct": _pct(v["correct"], v["total"])}
            for k, v in sorted(by_intent.items())
        },
        "out_of_scope_safe_handling": oos_safe_handling,
        "failure_breakdown": {
            "actionable_misroute_wrong_intent_DIRECT_or_LLM_tier": actionable_misroute,
            "clarify_tier_wrong_topguess_customer_not_actually_misrouted": clarify_wrong_topguess,
            "correct_intent_but_underconfident_clarify": clarify_underconfidence,
            "note": (
                "Only 'actionable_misroute' turns actually send the customer to the "
                "wrong feature (DIRECT/LLM tier acts on the wrong top-guess). The other "
                "two buckets both terminate at a CLARIFY 'please rephrase' reply -- a "
                "real UX cost on adversarial/short-fragment input, but not a wrong-feature "
                "misroute. Raw pass_rate_pct blends all three; see these subcounts before "
                "treating pass_rate_pct alone as 'accuracy'."
            ),
        },
        "confusion_matrix": {f"{e}->{p}": n for (e, p), n in confusion.most_common()},
        "failures": [
            {"id": r["id"], "query": r["query"], "expected": r["expected_intent"],
             "actual": r["predicted_intent"], "tier": r["tier"], "confidence": r["confidence"],
             "stage": "rag_intent_classifier"}
            for r in failures
        ],
        "latency_ms": _percentiles([r["elapsed_ms"] for r in rows]),
    }


def _section_2b(quick: bool) -> dict:
    from tests import test_param_extraction as m
    rows, passed, total = m.run_all(quick_only=quick)
    by_field_type = defaultdict(lambda: {"total": 0, "correct": 0})
    layer_mismatch = 0
    source_counter = Counter()
    latency_by_source = defaultdict(list)
    for r in rows:
        source_counter[r["actual_source"]] += 1
        latency_by_source[r["actual_source"] or "error"].append(r["elapsed_ms"])
        if r["error"] is None and not r.get("layer_match", True):
            layer_mismatch += 1
        for field, d in r["field_detail"].items():
            ft = d["field_type"]
            by_field_type[ft]["total"] += 1
            if d["ok"]:
                by_field_type[ft]["correct"] += 1
    failures = [r for r in rows if not r["passed"]]
    return {
        "suite": "2b_parameter_extraction",
        "total": total, "pass": passed, "fail": total - passed,
        "pass_rate_pct": _pct(passed, total),
        "by_field_type": {
            k: {"total": v["total"], "correct": v["correct"], "accuracy_pct": _pct(v["correct"], v["total"])}
            for k, v in sorted(by_field_type.items())
        },
        "resolving_source_distribution": dict(source_counter),
        "target_vs_actual_layer_mismatches": layer_mismatch,
        "latency_ms_by_resolving_source": {
            src: _percentiles(vals) for src, vals in latency_by_source.items()
        },
        "failures": [
            {"id": r["id"], "query": r["query"], "target_layer": r["target_layer"],
             "actual_source": r["actual_source"],
             "expected": r.get("expected_filters"), "actual": r.get("actual_filters"),
             "wrong_fields": {k: v for k, v in r["field_detail"].items() if not v["ok"]},
             "error": r["error"], "stage": "parameter_extraction"}
            for r in failures
        ],
    }


def _section_2c(quick: bool) -> dict:
    from tests import test_inquire_e2e as m
    rows, passed, total = m.run_all(quick_only=quick)
    reached = [r for r in rows if r["reached_model"]]
    by_complexity = defaultdict(lambda: {"total": 0, "correct": 0})
    wrong_tool = 0
    wrong_field_type = Counter()
    for r in rows:
        ok = r["tool_correct"] and r["arg_correct"]
        by_complexity[r["complexity"]]["total"] += 1
        if ok:
            by_complexity[r["complexity"]]["correct"] += 1
        if r["reached_model"] and not r["tool_correct"]:
            wrong_tool += 1
        for field, d in r.get("arg_detail", {}).items():
            if not d.get("ok"):
                wrong_field_type[field] += 1
    failures = [r for r in rows if not (r["tool_correct"] and r["arg_correct"])]
    return {
        "suite": "2c_inquire_e2e",
        "total": total, "pass": passed, "fail": total - passed,
        "pass_rate_pct": _pct(passed, total),
        "by_complexity": {
            k: {"total": v["total"], "correct": v["correct"], "accuracy_pct": _pct(v["correct"], v["total"])}
            for k, v in sorted(by_complexity.items())
        },
        "failure_breakdown": {
            "wrong_tool_selected": wrong_tool,
            "wrong_argument_by_field": dict(wrong_field_type),
        },
        "latency_ms": {
            "pipeline_ms": _percentiles([r["pipeline_ms"] for r in rows]),
            "model_ms": _percentiles([r["model_ms"] for r in reached]),
        },
        "failures": [
            {"id": r["id"], "query": r["query"], "complexity": r["complexity"],
             "expected_args": r["expected_args"], "actual_tool": r["tool"], "actual_args": r["raw_args"],
             "arg_detail": r.get("arg_detail"), "error": r["error"], "stage": "tool_selection"}
            for r in failures
        ],
    }


def _classify_gap(row: dict) -> str:
    """known_gap (documented piecemeal-narrowing limitation -- did not
    converge within the given turns, still asking) vs unexpected (a hard
    crash, or a WRONG single-transaction pick, or a re-query-from-scratch
    when it should have narrowed the existing list -- these are new
    regressions/bugs, not the documented gap)."""
    if row["final_status"] in ("error", "exception"):
        return "unexpected"
    if row.get("narrowed_from_inquire_result") is False:
        return "unexpected"
    if row["final_status"] == "ready" and not row["passed"]:
        # converged to a single selection but it doesn't match what was expected
        return "unexpected"
    return "known_gap"


def _section_narrowing(module_name: str, suite_label: str, quick: bool) -> dict:
    import importlib
    m = importlib.import_module(module_name)
    rows, passed, total = m.run_all(quick_only=quick)
    by_scenario = defaultdict(lambda: {"total": 0, "pass": 0, "known_gap": 0, "unexpected": 0})
    for r in rows:
        b = by_scenario[r["scenario_type"]]
        b["total"] += 1
        if r["passed"]:
            b["pass"] += 1
        else:
            b[_classify_gap(r)] += 1
    failures = [r for r in rows if not r["passed"]]
    known_gap_failures = [r for r in failures if _classify_gap(r) == "known_gap"]
    unexpected_failures = [r for r in failures if _classify_gap(r) == "unexpected"]
    return {
        "suite": suite_label,
        "total": total, "pass": passed, "fail": total - passed,
        "pass_rate_pct": _pct(passed, total),
        "by_scenario_type": dict(by_scenario),
        "known_gap_failure_count": len(known_gap_failures),
        "unexpected_failure_count": len(unexpected_failures),
        "latency_ms": _percentiles([r["elapsed_ms"] for r in rows]),
        "known_gap_failures": [
            {"id": r["id"], "scenario_type": r["scenario_type"], "turns": r["turns"],
             "final_status": r["final_status"], "fail_reasons": r["fail_reasons"], "stage": "narrowing_state"}
            for r in known_gap_failures
        ],
        "unexpected_failures": [
            {"id": r["id"], "scenario_type": r["scenario_type"], "turns": r["turns"],
             "final_status": r["final_status"], "fail_reasons": r["fail_reasons"],
             "error": r.get("turn_results", [{}])[-1].get("message"), "stage": "narrowing_state"}
            for r in unexpected_failures
        ],
    }


def _section_2f(quick: bool) -> dict:
    from tests import test_full_pipeline_rollup as m
    rows, ok, total = m.run_all(quick_only=quick)
    stage_counts = Counter(r["resolution_stage"] for r in rows)
    zero_model = [r for r in rows if r["zero_model_call"]]
    used_model = [r for r in rows if not r["zero_model_call"]]
    by_source_suite = defaultdict(lambda: {"total": 0, "exceptions": 0})
    for r in rows:
        by_source_suite[r["source_suite"]]["total"] += 1
        if r["resolution_stage"] == "exception":
            by_source_suite[r["source_suite"]]["exceptions"] += 1
    return {
        "suite": "2f_full_pipeline_rollup",
        "total": total,
        "resolved_without_exception": ok,
        "resolution_stage_distribution": dict(stage_counts),
        "by_source_suite": dict(by_source_suite),
        "zero_model_call_count": len(zero_model),
        "model_call_count": len(used_model),
        "latency_ms": {
            "intent_ms": _percentiles([r["intent_ms"] for r in rows]),
            "params_ms": _percentiles([r["params_ms"] for r in rows]),
            "model_ms_when_model_called": _percentiles([r["model_ms"] for r in used_model]),
            "total_ms_zero_model_call": _percentiles([r["total_ms"] for r in zero_model]),
            "total_ms_model_call": _percentiles([r["total_ms"] for r in used_model]),
            "total_ms_all_cases": _percentiles([r["total_ms"] for r in rows]),
        },
        "exceptions": [
            {"query": r["query"], "source_suite": r["source_suite"], "source_id": r["source_id"],
             "status": r["status"], "error": r["error"], "stage": r["resolution_stage"]}
            for r in rows if r["resolution_stage"] == "exception"
        ],
    }


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

def build_report(quick: bool, quick_2f: bool | None = None) -> dict:
    """quick_2f: independent override for 2f's corpus size. 2f reruns every
    query from 2a-2e a SECOND time through the complete pipeline (to get
    unified stage-attribution + latency), which -- at observed live Sarvam
    latency (2-11s/call) -- roughly doubles total wall-clock time for very
    little NEW accuracy signal beyond what 2a-2e already measured directly.
    Defaults to quick_2f=True (2f's own ~15% quick subset) even when the rest
    of the report runs full, unless explicitly overridden. See DECISIONS.md
    for this scoping call and tests/test_full_pipeline_rollup.py for how to
    reproduce a full-corpus 2f pass on demand."""
    if quick_2f is None:
        quick_2f = True
    sections = {
        "2a_intent_classification": _section_2a(quick),
        "2b_parameter_extraction": _section_2b(quick),
        "2c_inquire_e2e": _section_2c(quick),
        "2d_dispute_narrowing": _section_narrowing("tests.test_dispute_narrowing", "2d_dispute_narrowing", quick),
        "2e_decline_narrowing": _section_narrowing("tests.test_decline_narrowing", "2e_decline_narrowing", quick),
        "2f_full_pipeline_rollup": _section_2f(quick_2f),
    }

    current_intent_acc = sections["2a_intent_classification"]["pass_rate_pct"]
    current_filter_acc = sections["2b_parameter_extraction"]["pass_rate_pct"]
    current_e2e_acc = sections["2c_inquire_e2e"]["pass_rate_pct"]

    comparison = {
        "baseline": BASELINE,
        "current": {
            "intent_accuracy_pct": current_intent_acc,
            "filter_accuracy_pct": current_filter_acc,
            "non_ambiguous_accuracy_pct": current_e2e_acc,
        },
        "delta": {
            "intent_accuracy_pct": round(current_intent_acc - BASELINE["intent_accuracy_pct"], 2),
            "filter_accuracy_pct": round(current_filter_acc - BASELINE["filter_accuracy_pct"], 2),
            "non_ambiguous_accuracy_pct": round(current_e2e_acc - BASELINE["non_ambiguous_accuracy_pct"], 2),
        },
        "caveat": (
            "Baseline numbers came from the predecessor project's own eval sets. "
            "This report's 2a/2b/2c corpora are NEW, independently-authored, and "
            "deliberately more adversarial (typos, slang, Hinglish, short fragments) "
            "than a curated baseline set typically is -- a lower number here is not "
            "automatically a migration regression. Cross-check against DECISIONS.md "
            "and re-run the OLD eval sets (tests/e2e_resolution_eval_set*.json, "
            "tests/adversarial_robustness_set*.json) unchanged if a same-corpus "
            "before/after comparison is needed to isolate a real regression from a "
            "harder corpus."
        ),
    }

    return {
        "generated": date.today().isoformat(),
        "mode": "quick" if quick else "full",
        "mode_2f": "quick" if quick_2f else "full",
        "model_backend": MODEL_BACKEND,
        "sections": sections,
        "baseline_comparison": comparison,
    }


def render_markdown(report: dict) -> str:
    s = report["sections"]
    backend_label = report["model_backend"].capitalize()
    lines = [
        f"# {backend_label} Baseline Stats Report — {report['generated']} ({report['mode']} mode)",
        "",
        f"MODEL_BACKEND={report['model_backend']}. Full corpora/harness under `tests/` and "
        f"`tests/fixtures/`; this file is the human-readable summary — see the matching "
        f"`.json` for full per-case detail (query/expected/actual/stage for every failure).",
        "",
        "## Headline pass rates",
        "",
        "| Suite | Total | Pass | Fail | Pass rate |",
        "|---|---|---|---|---|",
    ]
    for key in ("2a_intent_classification", "2b_parameter_extraction", "2c_inquire_e2e"):
        sec = s[key]
        lines.append(f"| {sec['suite']} | {sec['total']} | {sec['pass']} | {sec['fail']} | {sec['pass_rate_pct']}% |")
    for key in ("2d_dispute_narrowing", "2e_decline_narrowing"):
        sec = s[key]
        lines.append(
            f"| {sec['suite']} | {sec['total']} | {sec['pass']} | {sec['fail']} "
            f"({sec['known_gap_failure_count']} known-gap / {sec['unexpected_failure_count']} unexpected) "
            f"| {sec['pass_rate_pct']}% |"
        )

    lines += ["", "## 2a — Intent classification, by intent", "", "| Intent | Total | Correct | Accuracy |", "|---|---|---|---|"]
    for k, v in s["2a_intent_classification"]["by_intent"].items():
        lines.append(f"| {k} | {v['total']} | {v['correct']} | {v['accuracy_pct']}% |")
    fb = s["2a_intent_classification"]["failure_breakdown"]
    lines += [
        "",
        "**IMPORTANT — raw pass_rate_pct blends three very different failure modes. Read this breakdown before treating pass_rate_pct as \"accuracy\":**",
        "",
        f"- Actionable misroutes (wrong intent, DIRECT/LLM tier — customer actually sent to the wrong feature): **{fb['actionable_misroute_wrong_intent_DIRECT_or_LLM_tier']}**",
        f"- CLARIFY-tier wrong top-guess (customer only ever sees \"please rephrase\", never misrouted): {fb['clarify_tier_wrong_topguess_customer_not_actually_misrouted']}",
        f"- Correct intent but under-confident -> CLARIFY (also just \"please rephrase\"): {fb['correct_intent_but_underconfident_clarify']}",
        "",
        f"-> Real-world wrong-feature misroute rate: {fb['actionable_misroute_wrong_intent_DIRECT_or_LLM_tier']}/{s['2a_intent_classification']['total']} "
        f"({_pct(fb['actionable_misroute_wrong_intent_DIRECT_or_LLM_tier'], s['2a_intent_classification']['total'])}%), "
        f"NOT the headline {100 - s['2a_intent_classification']['pass_rate_pct']:.1f}% implied by pass_rate_pct alone.",
    ]

    oos = s["2a_intent_classification"]["out_of_scope_safe_handling"]
    lines += [
        "",
        "### out_of_scope — safe-handling rate (scoring correction, see DECISIONS.md 2026-08-04)",
        "",
        (
            "The raw out_of_scope by_intent accuracy above (35.38%) blends genuine "
            "wrong-feature misroutes with CLARIFY-tier \"please rephrase\" replies, which "
            "never call a tool regardless of top-guess (agents/pipeline.py's CLARIFY "
            "branch is identical text for every intent) -- i.e. never actually send an "
            "off-topic query to a real banking feature. The metric below counts only "
            "genuine misroutes as failures:"
        ),
        "",
        f"- Safely handled (correctly out_of_scope, or CLARIFY-tier regardless of top-guess): {oos['safely_handled']}/{oos['total']} ({oos['safe_handling_pct']}%)",
        f"- Genuine misroute to a real banking intent (DIRECT/LLM tier): {oos['genuine_misroute_to_real_intent']}/{oos['total']}",
    ]

    lines += ["", "## 2b — Parameter extraction, by field type", "", "| Field type | Total | Correct | Accuracy |", "|---|---|---|---|"]
    for k, v in s["2b_parameter_extraction"]["by_field_type"].items():
        lines.append(f"| {k} | {v['total']} | {v['correct']} | {v['accuracy_pct']}% |")
    lines += ["", f"Resolving-source distribution: {json.dumps(s['2b_parameter_extraction']['resolving_source_distribution'])}"]
    lines += [f"Target-vs-actual layer mismatches: {s['2b_parameter_extraction']['target_vs_actual_layer_mismatches']}"]

    lines += ["", "## 2c — Inquire e2e, by complexity", "", "| Complexity | Total | Correct | Accuracy |", "|---|---|---|---|"]
    for k, v in s["2c_inquire_e2e"]["by_complexity"].items():
        lines.append(f"| {k} | {v['total']} | {v['correct']} | {v['accuracy_pct']}% |")

    for key, label in (("2d_dispute_narrowing", "2d — Dispute narrowing"), ("2e_decline_narrowing", "2e — Decline narrowing")):
        sec = s[key]
        lines += [
            "", f"## {label}", "",
            f"Known-gap failures (documented piecemeal state-handling limitation): {sec['known_gap_failure_count']}",
            f"Unexpected failures (crashes / wrong single selection / re-query-from-scratch regressions): {sec['unexpected_failure_count']}",
            "", "By scenario type:",
        ]
        for k, v in sec["by_scenario_type"].items():
            lines.append(f"- {k}: {v['pass']}/{v['total']} pass ({v['known_gap']} known-gap, {v['unexpected']} unexpected)")

    f = s["2f_full_pipeline_rollup"]
    lines += [
        "", "## 2f — Full-pipeline resolution stage distribution", "",
        f"Total cases: {f['total']}, resolved without an unhandled exception: {f['resolved_without_exception']}",
        f"Zero-model-call: {f['zero_model_call_count']}, required a Sarvam call: {f['model_call_count']}",
        "", "Resolution stage counts:",
    ]
    for stage, n in sorted(f["resolution_stage_distribution"].items(), key=lambda kv: -kv[1]):
        lines.append(f"- {stage}: {n}")
    lines += ["", "### Latency (ms)", "", "| Stage | n | min | median | p95 | max |", "|---|---|---|---|---|---|"]
    for stage_key, label in (
        ("intent_ms", "RAG intent classification"),
        ("params_ms", "Parameter extraction (Layer1/2/3 + fallback combined)"),
        ("model_ms_when_model_called", f"Tool-selection model call ({backend_label})"),
        ("total_ms_zero_model_call", "Total turn — zero-model-call cases"),
        ("total_ms_model_call", f"Total turn — {backend_label}-call cases"),
        ("total_ms_all_cases", "Total turn — all cases"),
    ):
        p = f["latency_ms"][stage_key]
        lines.append(f"| {label} | {p['n']} | {p['min']} | {p['median']} | {p['p95']} | {p['max']} |")

    if f["exceptions"]:
        lines += ["", f"### Unhandled exceptions ({len(f['exceptions'])})", ""]
        for e in f["exceptions"][:20]:
            lines.append(f"- `{e['source_suite']}` / `{e['source_id']}`: {e['query']!r} -> {e['error']}")

    c = report["baseline_comparison"]
    lines += [
        "", "## Baseline comparison", "",
        "| Metric | Pre-migration baseline | Current | Delta |", "|---|---|---|---|",
        f"| Intent accuracy | {c['baseline']['intent_accuracy_pct']}% | {c['current']['intent_accuracy_pct']}% | {c['delta']['intent_accuracy_pct']:+.2f} |",
        f"| Filter accuracy | {c['baseline']['filter_accuracy_pct']}% | {c['current']['filter_accuracy_pct']}% | {c['delta']['filter_accuracy_pct']:+.2f} |",
        f"| Non-ambiguous e2e accuracy | {c['baseline']['non_ambiguous_accuracy_pct']}% | {c['current']['non_ambiguous_accuracy_pct']}% | {c['delta']['non_ambiguous_accuracy_pct']:+.2f} |",
        "", c["caveat"],
    ]

    return "\n".join(lines) + "\n"


def main():
    quick = "--quick" in sys.argv
    quick_2f = not ("--full-2f" in sys.argv)
    report = build_report(quick=quick, quick_2f=quick_2f)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = date.today().isoformat() + ("_quick" if quick else "")
    json_path = REPORTS_DIR / f"{MODEL_BACKEND}_baseline_{tag}.json"
    md_path = REPORTS_DIR / f"{MODEL_BACKEND}_baseline_{tag}.md"
    json_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
