import argparse
import json
import math
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from rag.intent_classifier import classify_intent


def percentile(values, p):
    if not values:
        return 0.0

    values = sorted(values)

    if len(values) == 1:
        return values[0]

    k = (len(values) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)

    if f == c:
        return values[int(k)]

    return values[f] * (c - k) + values[c] * (k - f)


def latency_stats(values):
    if not values:
        return {}

    return {
        "n": len(values),
        "min_ms": min(values),
        "mean_ms": statistics.mean(values),
        "median_ms": statistics.median(values),
        "p90_ms": percentile(values, 0.90),
        "p95_ms": percentile(values, 0.95),
        "p99_ms": percentile(values, 0.99),
        "max_ms": max(values),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Standalone RAG intent-classification evaluator"
    )

    parser.add_argument(
        "eval_file",
        help="Path to the held-out intent evaluation JSON"
    )

    parser.add_argument(
        "--output",
        default="tests/results/rag_intent_eval_raw.json",
        help="Output JSON path"
    )

    args = parser.parse_args()

    eval_path = Path(args.eval_file)
    output_path = Path(args.output)

    with eval_path.open("r", encoding="utf-8") as f:
        eval_data = json.load(f)

    # Support either:
    # {"cases": [...]}
    # or a raw [...]
    if isinstance(eval_data, dict):
        cases = eval_data["cases"]
        description = eval_data.get("description")
    else:
        cases = eval_data
        description = None

    print("=" * 72)
    print("RAG-ONLY INTENT CLASSIFICATION EVALUATION")
    print("=" * 72)

    print(f"\nEvaluation corpus : {eval_path}")
    print(f"Cases             : {len(cases)}")

    # ---------------------------------------------------------
    # FIRST QUERY / COLD-ish MEASUREMENT
    # ---------------------------------------------------------
    #
    # This includes lazy loading of BM25/Chroma caused by the
    # first classify_intent() call.
    #
    # Embedding-model import/startup may already happen before
    # this timer depending on rag.embeddings implementation,
    # so we label this "first-query latency", NOT total process
    # cold-start latency.
    # ---------------------------------------------------------

    warmup_query = "show my recent transactions"

    print("\nInitializing RAG engine...")

    cold_start = time.perf_counter()

    warmup_prediction = classify_intent(warmup_query)

    cold_end = time.perf_counter()

    first_query_latency_ms = (
        cold_end - cold_start
    ) * 1000

    print(
        f"First-query / lazy-init latency: "
        f"{first_query_latency_ms:.2f} ms"
    )

    print(
        f"Warm-up prediction: "
        f"{warmup_prediction['intent']} / "
        f"{warmup_prediction['decision']}"
    )

    print("\nRunning held-out evaluation...\n")

    # ---------------------------------------------------------
    # METRICS
    # ---------------------------------------------------------

    total = 0
    correct_count = 0

    decision_counts = Counter()
    expected_counts = Counter()
    predicted_counts = Counter()

    by_intent = defaultdict(
        lambda: {
            "total": 0,
            "correct": 0,
            "latencies": [],
        }
    )

    by_style = defaultdict(
        lambda: {
            "total": 0,
            "correct": 0,
            "latencies": [],
        }
    )

    by_decision = defaultdict(
        lambda: {
            "total": 0,
            "correct": 0,
            "latencies": [],
        }
    )

    confusion = defaultdict(Counter)

    all_latencies = []

    actionable_misroutes = 0

    wrong_top_guess_clarify = 0
    correct_but_clarify = 0

    oos_total = 0
    oos_safe = 0
    oos_actionable_misroutes = 0

    raw_cases = []

    # ---------------------------------------------------------
    # RUN EVALUATION
    # ---------------------------------------------------------

    for index, case in enumerate(cases, start=1):

        query = case["query"]

        expected = (
            case.get("expected_intent")
            or case.get("expected")
            or case.get("intent")
        )

        if expected is None:
            raise ValueError(
                f"Case {case.get('id', index)} has no expected intent"
            )

        start = time.perf_counter()

        prediction = classify_intent(query)

        end = time.perf_counter()

        latency_ms = (end - start) * 1000

        predicted = prediction["intent"]
        decision = prediction["decision"]

        correct = predicted == expected

        total += 1

        expected_counts[expected] += 1
        predicted_counts[predicted] += 1
        decision_counts[decision] += 1

        confusion[expected][predicted] += 1

        all_latencies.append(latency_ms)

        by_intent[expected]["total"] += 1
        by_intent[expected]["latencies"].append(latency_ms)

        by_decision[decision]["total"] += 1
        by_decision[decision]["latencies"].append(latency_ms)

        style = (
            case.get("style")
            or case.get("category")
            or case.get("query_style")
            or "unspecified"
        )

        by_style[style]["total"] += 1
        by_style[style]["latencies"].append(latency_ms)

        if correct:
            correct_count += 1
            by_intent[expected]["correct"] += 1
            by_decision[decision]["correct"] += 1
            by_style[style]["correct"] += 1

        # -----------------------------------------------------
        # OPERATIONAL ROUTING METRICS
        # -----------------------------------------------------

        # Wrong intent + system actually proceeds with that
        # intent = genuine wrong-feature routing risk.
        if not correct and decision in ("DIRECT", "LLM"):
            actionable_misroutes += 1

        # Wrong top guess, but customer is asked to clarify.
        if not correct and decision == "CLARIFY":
            wrong_top_guess_clarify += 1

        # RAG actually guessed correctly but confidence policy
        # still refused to route.
        if correct and decision == "CLARIFY":
            correct_but_clarify += 1

        # Out-of-scope operational safety.
        if expected == "out_of_scope":

            oos_total += 1

            # Safe if:
            #   1. correctly classified OOS
            #   OR
            #   2. CLARIFY prevents execution of wrong feature
            if correct or decision == "CLARIFY":
                oos_safe += 1

            if (
                not correct
                and decision in ("DIRECT", "LLM")
            ):
                oos_actionable_misroutes += 1

        # -----------------------------------------------------
        # RETRIEVAL DETAILS
        # -----------------------------------------------------

        retrieved = prediction.get("results", [])

        top_rrf = max(
            (
                r.get("rrf_score", 0.0)
                for r in retrieved
            ),
            default=0.0,
        )

        raw_cases.append(
            {
                "id": case.get("id", str(index)),
                "query": query,

                "expected_intent": expected,
                "predicted_intent": predicted,

                "correct": correct,

                "decision": decision,
                "confidence": prediction["confidence"],
                "margin": prediction.get("margin"),
                "agreement": prediction.get("agreement"),
                "runner_up": prediction.get("runner_up"),

                "intent_scores": prediction.get(
                    "intent_scores",
                    {}
                ),

                "top_rrf": top_rrf,

                "latency_ms": latency_ms,

                "style": style,

                "metadata": {
                    k: v
                    for k, v in case.items()
                    if k not in {
                        "id",
                        "query",
                        "expected_intent",
                    }
                },

                "retrieved_examples": [
                    {
                        "id": r.get("id"),
                        "text": r.get("text"),
                        "intent": r.get("intent"),
                        "category": r.get("category"),
                        "rrf_score": r.get("rrf_score"),
                        "source_score": r.get("score"),
                    }
                    for r in retrieved
                ],
            }
        )

        if index % 25 == 0 or index == total:
            print(
                f"\rProcessed {index}/{len(cases)}",
                end="",
                flush=True,
            )

    print()

    # ---------------------------------------------------------
    # BUILD SUMMARY
    # ---------------------------------------------------------

    accuracy = correct_count / total if total else 0

    intent_summary = {}

    for intent, stats in sorted(by_intent.items()):

        intent_summary[intent] = {
            "total": stats["total"],
            "correct": stats["correct"],
            "incorrect": (
                stats["total"] - stats["correct"]
            ),
            "accuracy": (
                stats["correct"] / stats["total"]
                if stats["total"]
                else 0
            ),
            "latency": latency_stats(
                stats["latencies"]
            ),
        }

    decision_summary = {}

    for decision, stats in sorted(
        by_decision.items()
    ):

        decision_summary[decision] = {
            "total": stats["total"],
            "correct": stats["correct"],
            "incorrect": (
                stats["total"] - stats["correct"]
            ),
            "accuracy": (
                stats["correct"] / stats["total"]
                if stats["total"]
                else 0
            ),
            "latency": latency_stats(
                stats["latencies"]
            ),
        }

    style_summary = {}

    for style, stats in sorted(by_style.items()):

        style_summary[style] = {
            "total": stats["total"],
            "correct": stats["correct"],
            "incorrect": (
                stats["total"] - stats["correct"]
            ),
            "accuracy": (
                stats["correct"] / stats["total"]
                if stats["total"]
                else 0
            ),
            "latency": latency_stats(
                stats["latencies"]
            ),
        }

    confusion_dict = {
        expected: dict(predictions)
        for expected, predictions
        in confusion.items()
    }

    report = {
        "metadata": {
            "generated_at": datetime.now().isoformat(),
            "evaluation_file": str(eval_path),
            "evaluation_description": description,
            "total_cases": total,
            "warmup_query": warmup_query,
        },

        "headline": {
            "total": total,
            "correct": correct_count,
            "incorrect": total - correct_count,
            "raw_accuracy": accuracy,

            "actionable_misroutes": actionable_misroutes,
            "actionable_misroute_rate": (
                actionable_misroutes / total
                if total else 0
            ),

            "wrong_top_guess_but_clarify":
                wrong_top_guess_clarify,

            "correct_intent_but_clarify":
                correct_but_clarify,
        },

        "out_of_scope_safety": {
            "total": oos_total,
            "safely_handled": oos_safe,
            "safe_handling_rate": (
                oos_safe / oos_total
                if oos_total else 0
            ),
            "actionable_misroutes":
                oos_actionable_misroutes,
        },

        "latency": {
            "first_query_lazy_init_ms":
                first_query_latency_ms,

            "steady_state":
                latency_stats(all_latencies),
        },

        "decision_distribution":
            dict(decision_counts),

        "expected_distribution":
            dict(expected_counts),

        "predicted_distribution":
            dict(predicted_counts),

        "by_intent":
            intent_summary,

        "by_decision":
            decision_summary,

        "by_style":
            style_summary,

        "confusion_matrix":
            confusion_dict,

        "cases":
            raw_cases,
    }

    # ---------------------------------------------------------
    # CONSOLE REPORT
    # ---------------------------------------------------------

    print("\n" + "=" * 72)
    print("HEADLINE RESULTS")
    print("=" * 72)

    print(f"Total              : {total}")
    print(f"Correct            : {correct_count}")
    print(f"Incorrect          : {total - correct_count}")
    print(f"Raw accuracy       : {accuracy:.2%}")

    print(
        f"Actionable misroute: "
        f"{actionable_misroutes}/{total} "
        f"({actionable_misroutes / total:.2%})"
    )

    print(
        f"Wrong + CLARIFY    : "
        f"{wrong_top_guess_clarify}"
    )

    print(
        f"Correct + CLARIFY  : "
        f"{correct_but_clarify}"
    )

    print("\n" + "=" * 72)
    print("ACCURACY BY INTENT")
    print("=" * 72)

    for intent, stats in intent_summary.items():

        print(
            f"{intent:<18} "
            f"{stats['correct']:>3}/"
            f"{stats['total']:<3} "
            f"{stats['accuracy']:>8.2%}"
        )

    print("\n" + "=" * 72)
    print("DECISION TIERS")
    print("=" * 72)

    for decision in (
        "DIRECT",
        "LLM",
        "CLARIFY",
    ):

        stats = decision_summary.get(decision)

        if not stats:
            continue

        print(
            f"{decision:<10} "
            f"{stats['total']:>4} cases | "
            f"accuracy {stats['accuracy']:.2%}"
        )

    print("\n" + "=" * 72)
    print("OUT-OF-SCOPE SAFETY")
    print("=" * 72)

    if oos_total:

        print(
            f"Safely handled     : "
            f"{oos_safe}/{oos_total} "
            f"({oos_safe / oos_total:.2%})"
        )

        print(
            f"Actual misroutes   : "
            f"{oos_actionable_misroutes}/"
            f"{oos_total}"
        )

    print("\n" + "=" * 72)
    print("STEADY-STATE RAG LATENCY")
    print("=" * 72)

    lat = latency_stats(all_latencies)

    print(
        f"Min       : {lat['min_ms']:.2f} ms"
    )
    print(
        f"Mean      : {lat['mean_ms']:.2f} ms"
    )
    print(
        f"Median    : {lat['median_ms']:.2f} ms"
    )
    print(
        f"P90       : {lat['p90_ms']:.2f} ms"
    )
    print(
        f"P95       : {lat['p95_ms']:.2f} ms"
    )
    print(
        f"P99       : {lat['p99_ms']:.2f} ms"
    )
    print(
        f"Max       : {lat['max_ms']:.2f} ms"
    )

    print(
        f"\nFirst query / lazy init: "
        f"{first_query_latency_ms:.2f} ms"
    )

    # ---------------------------------------------------------
    # SAVE RAW JSON
    # ---------------------------------------------------------

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            report,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 72)
    print("OUTPUT")
    print("=" * 72)

    print(
        f"Raw evaluation written to:\n"
        f"{output_path}"
    )


if __name__ == "__main__":
    main()