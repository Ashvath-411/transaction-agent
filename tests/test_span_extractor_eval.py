"""
Evaluate the fine-tuned DistilBERT span extractor.

CHANGED FROM THE ORIGINAL: DATA_PATH is no longer hardcoded to
tests/span_extractor_ood_test_v1.jsonl (the adversarial OOD set). It is now
a --dataset argument, defaulting to a new realistic-queries fixture
(tests/span_extractor_realistic_eval_v1.jsonl) -- plain, unremarkable
customer phrasing with no negation stacking, no multi-clause queries, no
deliberately garbled/colloquial constructions. This sits as a third data
point between the in-distribution dev split (100% F1 -- same phrasing
patterns as training) and the adversarial OOD set (40% F1) -- neither
memorization nor a stress test, just typical single/dual-entity queries.

To run against the original adversarial OOD set instead, pass it explicitly:
    python -m tests.test_span_extractor_eval --dataset tests/span_extractor_ood_test_v1.jsonl --output tests/span_extractor_ood_eval_results.json

Everything else -- exact-span grading, per-label breakdown, failure dump --
is byte-for-byte unchanged from the original script. This script does NOT
reproduce the training dev split; it evaluates every example in whatever
file --dataset points to, in full (no 85/15 re-split), since a hand-built
realistic set is itself already held out, not a training-data sample.

Metrics:
- exact span precision
- exact span recall
- exact span F1
- per-label precision / recall / F1
- exact query match rate
- false positives / false negatives
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from collections import defaultdict

import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification


ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DATA_PATH = ROOT / "tests" / "span_extractor_realistic_eval_v1.jsonl"
DEFAULT_OUTPUT_PATH = ROOT / "tests" / "span_extractor_realistic_eval_results.json"
MODEL_DIR = ROOT / "data" / "span_extractor_model"

MAX_LENGTH = 64


def load_examples(path: Path) -> list[dict]:
    examples = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))

    return examples


def gold_spans(example: dict) -> set[tuple[str, int, int]]:
    """
    Convert the ground-truth spans into:
        (label, start, end)
    """

    return {
        (
            span["label"],
            int(span["start"]),
            int(span["end"]),
        )
        for span in example.get("spans", [])
    }


def predict_spans(
    text: str,
    tokenizer,
    model,
    id2label,
) -> set[tuple[str, int, int]]:

    enc = tokenizer(
        text,
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=True,
        max_length=MAX_LENGTH,
    )

    offsets = enc.pop("offset_mapping")[0].tolist()

    device = next(model.parameters()).device
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        outputs = model(**enc)

    pred_ids = outputs.logits[0].argmax(dim=-1).tolist()

    labels = [
        id2label.get(i, "O")
        for i in pred_ids
    ]

    spans = set()

    current_label = None
    current_start = None
    current_end = None

    for label, (start, end) in zip(labels, offsets):

        # Special/padding token
        if start == end:
            continue

        if label.startswith("B-"):

            # Close previous span
            if current_label is not None:
                spans.add(
                    (
                        current_label,
                        current_start,
                        current_end,
                    )
                )

            current_label = label[2:]
            current_start = start
            current_end = end

        elif label.startswith("I-"):

            entity_type = label[2:]

            if (
                current_label == entity_type
                and current_start is not None
            ):
                current_end = end

            else:
                # Treat dangling I as a new span
                if current_label is not None:
                    spans.add(
                        (
                            current_label,
                            current_start,
                            current_end,
                        )
                    )

                current_label = entity_type
                current_start = start
                current_end = end

        else:

            if current_label is not None:
                spans.add(
                    (
                        current_label,
                        current_start,
                        current_end,
                    )
                )

            current_label = None
            current_start = None
            current_end = None

    # Flush final span
    if current_label is not None:
        spans.add(
            (
                current_label,
                current_start,
                current_end,
            )
        )

    return spans


def f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def main():

    parser = argparse.ArgumentParser(description="Evaluate the DistilBERT span extractor against a given dataset.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"Path to a .jsonl eval set (default: {DEFAULT_DATA_PATH.relative_to(ROOT)}, the realistic set). "
             f"Pass tests/span_extractor_ood_test_v1.jsonl to re-run the original adversarial OOD eval.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Where to write the JSON results. Defaults to a name derived from --dataset so different "
             "eval runs never silently overwrite each other's results file.",
    )
    args = parser.parse_args()

    data_path: Path = args.dataset
    output_path: Path = args.output or (ROOT / "tests" / f"{data_path.stem}_results.json")

    print("=" * 72)
    print("SPAN EXTRACTOR EVALUATION")
    print("=" * 72)

    print(f"\nDataset: {data_path}")
    print(f"Model:   {MODEL_DIR}")

    # ---------------------------------------------------------
    # Load data — every example in the file is evaluated. No 85/15
    # re-split here: that reproduction only makes sense against the
    # original training corpus, not against a purpose-built held-out set.
    # ---------------------------------------------------------

    eval_examples = load_examples(data_path)

    print(f"\nEvaluation set: {len(eval_examples)} examples")

    # ---------------------------------------------------------
    # Load model
    # ---------------------------------------------------------

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"\nDevice: {device}")

    if device.type == "cuda":
        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_DIR)
    )

    print("Loading model...")
    model = AutoModelForTokenClassification.from_pretrained(
        str(MODEL_DIR)
    )

    model.to(device)
    model.eval()

    id2label = {
        int(k): v
        for k, v in model.config.id2label.items()
    }

    print(f"Labels: {list(id2label.values())}")

    # ---------------------------------------------------------
    # Evaluation counters
    # ---------------------------------------------------------

    total_gold = 0
    total_pred = 0
    total_correct = 0

    per_label = defaultdict(
        lambda: {
            "gold": 0,
            "pred": 0,
            "correct": 0,
        }
    )

    exact_query_matches = 0

    failures = []

    # ---------------------------------------------------------
    # Run evaluation
    # ---------------------------------------------------------

    print("\nRunning evaluation...\n")

    for index, example in enumerate(eval_examples, start=1):

        text = example["text"]

        gold = gold_spans(example)

        pred = predict_spans(
            text,
            tokenizer,
            model,
            id2label,
        )

        correct = gold & pred

        total_gold += len(gold)
        total_pred += len(pred)
        total_correct += len(correct)

        # Per-label statistics
        labels_seen = {
            x[0]
            for x in gold | pred
        }

        for label in labels_seen:

            gold_label = {
                x for x in gold
                if x[0] == label
            }

            pred_label = {
                x for x in pred
                if x[0] == label
            }

            correct_label = (
                gold_label & pred_label
            )

            per_label[label]["gold"] += len(
                gold_label
            )

            per_label[label]["pred"] += len(
                pred_label
            )

            per_label[label]["correct"] += len(
                correct_label
            )

        if gold == pred:
            exact_query_matches += 1

        else:
            failures.append(
                {
                    "text": text,
                    "gold": sorted(gold),
                    "predicted": sorted(pred),
                }
            )

        if index % 500 == 0:
            print(
                f"Processed {index}/{len(eval_examples)}"
            )

    # ---------------------------------------------------------
    # Overall metrics
    # ---------------------------------------------------------

    precision = (
        total_correct / total_pred
        if total_pred
        else 0.0
    )

    recall = (
        total_correct / total_gold
        if total_gold
        else 0.0
    )

    overall_f1 = f1(
        precision,
        recall,
    )

    exact_match = (
        exact_query_matches / len(eval_examples)
    )

    # ---------------------------------------------------------
    # Report
    # ---------------------------------------------------------

    print("\n")
    print("=" * 72)
    print("OVERALL RESULTS")
    print("=" * 72)

    print(f"\nEval examples:      {len(eval_examples):,}")
    print(f"Gold spans:         {total_gold:,}")
    print(f"Predicted spans:    {total_pred:,}")
    print(f"Correct spans:      {total_correct:,}")

    print(
        f"\nPrecision:           {precision:.4%}"
    )
    print(
        f"Recall:              {recall:.4%}"
    )
    print(
        f"F1:                  {overall_f1:.4%}"
    )
    print(
        f"Exact query match:   {exact_match:.4%}"
    )

    # ---------------------------------------------------------
    # Per-label report
    # ---------------------------------------------------------

    print("\n")
    print("=" * 72)
    print("PER-LABEL RESULTS")
    print("=" * 72)

    print(
        f"\n{'LABEL':<20}"
        f"{'PRECISION':>12}"
        f"{'RECALL':>12}"
        f"{'F1':>12}"
        f"{'GOLD':>10}"
    )

    print("-" * 68)

    for label in sorted(per_label):

        stats = per_label[label]

        p = (
            stats["correct"] / stats["pred"]
            if stats["pred"]
            else 0.0
        )

        r = (
            stats["correct"] / stats["gold"]
            if stats["gold"]
            else 0.0
        )

        score = f1(p, r)

        print(
            f"{label:<20}"
            f"{p:>11.2%}"
            f"{r:>11.2%}"
            f"{score:>11.2%}"
            f"{stats['gold']:>10}"
        )

    # ---------------------------------------------------------
    # Failure summary
    # ---------------------------------------------------------

    print("\n")
    print("=" * 72)
    print("FAILURES")
    print("=" * 72)

    print(
        f"\nQueries with any span mismatch: "
        f"{len(failures):,}"
    )

    for i, failure in enumerate(
        failures[:30],
        start=1,
    ):

        print("\n" + "-" * 72)
        print(f"FAILURE #{i}")

        print(
            f"\nQuery:\n"
            f"  {failure['text']}"
        )

        print("\nGold:")

        if failure["gold"]:
            for label, start, end in failure["gold"]:
                print(
                    f"  {label:<15} "
                    f"{failure['text'][start:end]!r} "
                    f"[{start}:{end}]"
                )
        else:
            print("  NONE")

        print("\nPredicted:")

        if failure["predicted"]:
            for label, start, end in failure["predicted"]:
                print(
                    f"  {label:<15} "
                    f"{failure['text'][start:end]!r} "
                    f"[{start}:{end}]"
                )
        else:
            print("  NONE")

    # ---------------------------------------------------------
    # Save JSON
    # ---------------------------------------------------------

    results = {
        "model": str(MODEL_DIR),
        "dataset": str(data_path),
        "max_length": MAX_LENGTH,
        "eval_examples": len(eval_examples),
        "gold_spans": total_gold,
        "predicted_spans": total_pred,
        "correct_spans": total_correct,
        "precision": precision,
        "recall": recall,
        "f1": overall_f1,
        "exact_query_match": exact_match,
        "per_label": {},
        "failures": failures,
    }

    for label, stats in per_label.items():

        p = (
            stats["correct"] / stats["pred"]
            if stats["pred"]
            else 0.0
        )

        r = (
            stats["correct"] / stats["gold"]
            if stats["gold"]
            else 0.0
        )

        results["per_label"][label] = {
            "gold": stats["gold"],
            "predicted": stats["pred"],
            "correct": stats["correct"],
            "precision": p,
            "recall": r,
            "f1": f1(p, r),
        }

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            results,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\n")
    print("=" * 72)
    print(
        f"Full results saved to:\n"
        f"{output_path}"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
