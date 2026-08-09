"""
Accuracy, confusion, and flow-statistics report for the full pre-pipeline eval.

Run directly:
    python -m tests.test_pipeline_accuracy_stats

Pytest:
    python -m pytest tests/test_pipeline_accuracy_stats.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.test_full_pipeline_eval import (
    FILTER_ACCURACY_FLOOR,
    INTENT_ACCURACY_FLOOR,
    evaluate_dataset,
)


REPORT_TXT = ROOT / "tests" / "pipeline_accuracy_stats_report.txt"
REPORT_JSON = ROOT / "tests" / "pipeline_accuracy_stats_results.json"


def _pct(numerator: int | float, denominator: int | float) -> float:
    return round((numerator / denominator * 100) if denominator else 0.0, 2)


def build_confusion_matrix(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    labels = sorted(
        {
            *(row["expected_intent"] for row in rows),
            *(row["predicted_intent"] for row in rows),
        }
    )
    matrix = {expected: {predicted: 0 for predicted in labels} for expected in labels}
    for row in rows:
        matrix[row["expected_intent"]][row["predicted_intent"]] += 1
    return matrix


def build_stats(rows: list[dict[str, Any]], summary: dict[str, Any]) -> dict[str, Any]:
    confusion = build_confusion_matrix(rows)
    intent_correct = sum(1 for row in rows if row["intent_match"])
    filter_correct = sum(1 for row in rows if row["filter_match"])
    non_ambiguous = [row for row in rows if "ambiguous" not in row["tags"]]
    non_ambiguous_filter_correct = sum(1 for row in non_ambiguous if row["filter_match"])

    by_expected = {}
    for expected in sorted({row["expected_intent"] for row in rows}):
        bucket = [row for row in rows if row["expected_intent"] == expected]
        by_expected[expected] = {
            "total": len(bucket),
            "intent_correct": sum(1 for row in bucket if row["intent_match"]),
            "intent_accuracy_pct": _pct(
                sum(1 for row in bucket if row["intent_match"]),
                len(bucket),
            ),
            "filter_correct": sum(1 for row in bucket if row["filter_match"]),
            "filter_accuracy_pct": _pct(
                sum(1 for row in bucket if row["filter_match"]),
                len(bucket),
            ),
        }

    by_tag = {}
    for tag in sorted({tag for row in rows for tag in row["tags"]}):
        bucket = [row for row in rows if tag in row["tags"]]
        by_tag[tag] = {
            "total": len(bucket),
            "intent_accuracy_pct": _pct(sum(1 for row in bucket if row["intent_match"]), len(bucket)),
            "filter_accuracy_pct": _pct(sum(1 for row in bucket if row["filter_match"]), len(bucket)),
        }

    failure_rows = [
        {
            "id": row["id"],
            "query": row["query"],
            "expected_intent": row["expected_intent"],
            "predicted_intent": row["predicted_intent"],
            "intent_match": row["intent_match"],
            "expected_filters": row["expected_filters"],
            "actual_filters": row["actual_filters"],
            "filter_match": row["filter_match"],
            "path": row["path"],
            "tier": row["intent"]["tier"],
            "confidence": row["intent"]["confidence"],
            "margin": row["intent"]["margin"],
        }
        for row in rows
        if not row["intent_match"] or not row["filter_match"]
    ]

    path_counts = Counter(row["path"] for row in rows)
    tier_counts = defaultdict(lambda: {"total": 0, "correct": 0})
    for row in rows:
        tier_counts[row["intent"]["tier"]]["total"] += 1
        tier_counts[row["intent"]["tier"]]["correct"] += int(row["intent_match"])

    return {
        "generated": date.today().isoformat(),
        "dataset_size": len(rows),
        "floors": {
            "intent_accuracy_floor": INTENT_ACCURACY_FLOOR,
            "filter_accuracy_floor_non_ambiguous": FILTER_ACCURACY_FLOOR,
        },
        "overall": {
            "intent_correct": intent_correct,
            "intent_accuracy_pct": _pct(intent_correct, len(rows)),
            "filter_correct_all_cases": filter_correct,
            "filter_accuracy_pct_all_cases": _pct(filter_correct, len(rows)),
            "filter_correct_non_ambiguous": non_ambiguous_filter_correct,
            "filter_accuracy_pct_non_ambiguous": _pct(
                non_ambiguous_filter_correct,
                len(non_ambiguous),
            ),
        },
        "confusion_matrix": confusion,
        "by_expected_intent": by_expected,
        "by_confidence_tier": {
            tier: {
                "total": values["total"],
                "correct": values["correct"],
                "accuracy_pct": _pct(values["correct"], values["total"]),
            }
            for tier, values in sorted(tier_counts.items())
        },
        "flow_distribution_on_this_dataset": {
            path: {
                "count": count,
                "pct": _pct(count, len(rows)),
            }
            for path, count in sorted(path_counts.items())
        },
        "fast_path": {
            "resolution_rate": summary["fast_path_resolution_rate"],
            "accuracy_when_resolved": summary["fast_path_accuracy_when_resolved"],
        },
        "by_tag": by_tag,
        "timing": summary["timing"],
        "failures": failure_rows,
    }


def _render_confusion_table(matrix: dict[str, dict[str, int]]) -> list[str]:
    labels = sorted(matrix)
    width = max(12, *(len(label) for label in labels))
    header = "expected \\ predicted".ljust(width + 4) + " ".join(label.rjust(width) for label in labels)
    lines = [header, "-" * len(header)]
    for expected in labels:
        lines.append(
            expected.ljust(width + 4)
            + " ".join(str(matrix[expected][predicted]).rjust(width) for predicted in labels)
        )
    return lines


def render_stats_report(stats: dict[str, Any]) -> str:
    lines = [
        "HDFC Transaction Agent Accuracy / Confusion / Flow Stats",
        "=" * 72,
        "Dataset note: this reuses the author-written smoke dataset from test_full_pipeline_eval.py; numbers are regression indicators, not real-world accuracy proof.",
        f"Generated: {stats['generated']}",
        "",
        "Proposed pytest floors",
        "-" * 72,
        f"Intent accuracy floor: {stats['floors']['intent_accuracy_floor']:.0%}",
        f"Non-ambiguous filter accuracy floor: {stats['floors']['filter_accuracy_floor_non_ambiguous']:.0%}",
        "Rationale: this dataset intentionally includes typos, negation, confusable merchants, and ambiguous phrasing; these floors catch broken routing/extraction without pretending the authored dataset is a benchmark.",
        "",
        "Overall",
        "-" * 72,
        f"Dataset size: {stats['dataset_size']}",
        f"Intent accuracy: {stats['overall']['intent_correct']} / {stats['dataset_size']} ({stats['overall']['intent_accuracy_pct']}%)",
        f"Filter accuracy, all cases: {stats['overall']['filter_correct_all_cases']} / {stats['dataset_size']} ({stats['overall']['filter_accuracy_pct_all_cases']}%)",
        f"Filter accuracy, non-ambiguous cases: {stats['overall']['filter_correct_non_ambiguous']} ({stats['overall']['filter_accuracy_pct_non_ambiguous']}%)",
        "",
        "Intent Confusion Matrix",
        "-" * 72,
        *_render_confusion_table(stats["confusion_matrix"]),
        "",
        "Intent Accuracy By Confidence Tier",
        "-" * 72,
    ]

    for tier, values in stats["by_confidence_tier"].items():
        lines.append(
            f"{tier}: {values['correct']} / {values['total']} correct ({values['accuracy_pct']}%)"
        )

    lines.extend(["", "Flow Distribution On This Dataset", "-" * 72])
    for path, values in stats["flow_distribution_on_this_dataset"].items():
        lines.append(f"{path}: {values['count']} ({values['pct']}%)")

    fast = stats["fast_path"]
    lines.extend(
        [
            "",
            "Fast Path",
            "-" * 72,
            f"Resolution rate: {fast['resolution_rate']['count']} ({fast['resolution_rate']['pct']}%)",
            f"Accuracy when resolved: {fast['accuracy_when_resolved']['count']} / {fast['accuracy_when_resolved']['total']} ({fast['accuracy_when_resolved']['pct']}%)",
            "",
            "By Expected Intent",
            "-" * 72,
        ]
    )
    for intent, values in stats["by_expected_intent"].items():
        lines.append(
            f"{intent}: intent {values['intent_correct']} / {values['total']} ({values['intent_accuracy_pct']}%), "
            f"filters {values['filter_correct']} / {values['total']} ({values['filter_accuracy_pct']}%)"
        )

    lines.extend(["", "By Tag", "-" * 72])
    for tag, values in stats["by_tag"].items():
        lines.append(
            f"{tag}: n={values['total']} intent={values['intent_accuracy_pct']}% filters={values['filter_accuracy_pct']}%"
        )

    lines.extend(
        [
            "",
            "Timing",
            "-" * 72,
            f"Total: {stats['timing']['total_seconds']}s",
            f"Average: {stats['timing']['average_seconds']}s",
            "",
            "Failures / Mismatches",
            "-" * 72,
        ]
    )
    if not stats["failures"]:
        lines.append("No intent or filter mismatches.")
    else:
        for failure in stats["failures"]:
            lines.extend(
                [
                    f"[{failure['id']}] {failure['query']}",
                    f"  intent: expected={failure['expected_intent']} predicted={failure['predicted_intent']} match={failure['intent_match']} tier={failure['tier']} confidence={failure['confidence']} margin={failure['margin']}",
                    f"  filters match={failure['filter_match']} expected={json.dumps(failure['expected_filters'], sort_keys=True)} actual={json.dumps(failure['actual_filters'], sort_keys=True)}",
                    f"  path={failure['path']}",
                ]
            )

    return "\n".join(lines) + "\n"


def write_accuracy_stats() -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    rows, summary = evaluate_dataset()
    stats = build_stats(rows, summary)
    report = render_stats_report(stats)
    REPORT_TXT.write_text(report, encoding="utf-8")
    REPORT_JSON.write_text(
        json.dumps({"stats": stats, "summary": summary, "results": rows}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return rows, stats, report


def test_pipeline_accuracy_stats_above_smoke_floors():
    _rows, stats, _report = write_accuracy_stats()
    assert stats["overall"]["intent_accuracy_pct"] >= INTENT_ACCURACY_FLOOR * 100
    assert stats["overall"]["filter_accuracy_pct_non_ambiguous"] >= FILTER_ACCURACY_FLOOR * 100
    assert stats["dataset_size"] >= 40
    assert REPORT_TXT.exists()
    assert REPORT_JSON.exists()


def main() -> None:
    _rows, _stats, report = write_accuracy_stats()
    print(report)
    print(f"Text report written to: {REPORT_TXT}")
    print(f"Raw JSON written to: {REPORT_JSON}")


if __name__ == "__main__":
    main()
