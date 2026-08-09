"""
scripts/relabel_span_dataset.py

Phase 1a (Qwen fine-tuning data engineering): reformats
data/slot_training_set.jsonl's 26,100 BIO-span-labeled examples into
query -> resolved-JSON instruction-tuning pairs.

The span data stores raw surface text per field ("in february 2026", "over
5000", "card limit exceeded"), not the resolved target value an extraction
model actually needs to output (ISO dates, numeric amounts, canonical
merchant/category/decline_type strings). This script resolves each span
using the SAME deterministic helpers the live fast path
(extractors/fast_param_extractor.py) and extraction fallback
(extractors/parameter_extractor.py) already use and already trust, rather
than hand-rolling a second parser:
  - MERCHANT / EXCLUDE_MERCHANT -> resolve_merchant() + KNOWN_MERCHANTS gate
  - CATEGORY / EXCLUDE_CATEGORY -> _normalize_categories() (CATEGORY_KEYWORD_MAP)
  - DATE                        -> _extract_dates() against a FIXED reference
                                    "today" (see REFERENCE_TODAY below)
  - AMOUNT                      -> _extract_amounts()
  - DECLINE_TYPE                -> _DECLINE_PHRASES exact/substring match

Reference date: the corpus is synthetic/template-generated with no stored
"today" the relative date spans were resolved against, so one has to be
picked. REFERENCE_TODAY is fixed and recorded in the output metadata so
every relabeled date is reproducible and auditable, not silently arbitrary.

Multi-clause handling: spans carry a `clause` index (int) when the example
is a genuine per-merchant-scoped multi-clause query (KI-2 shape), or `null`
for a flat query. Grouped accordingly into either flat fields or a
`clauses` list (mirroring extractors/schema.py's FilterClause).

Failure policy: if ANY span in an example fails to resolve (unknown
merchant, unmapped category, unparseable date/amount, unrecognized decline
phrase), the WHOLE example is discarded -- a partially-wrong training
target is worse than one fewer example. Every discard is counted and
reasoned, broken out by span label and by family/filter_type, and written
to the stats report. Nothing is silently dropped.

Usage: python -m scripts.relabel_span_dataset
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from extractors.fast_param_extractor import _extract_dates, _extract_amounts, _DECLINE_PHRASES
from extractors.merchant_resolver import resolve_merchant, KNOWN_MERCHANTS
from extractors.parameter_extractor import _normalize_categories

SRC_PATH = Path("data/slot_training_set.jsonl")
OUT_PATH = Path("data/qwen_finetune_extraction_pairs.jsonl")
DISCARD_PATH = Path("data/qwen_finetune_extraction_discards.jsonl")
REPORT_PATH = Path("data/qwen_finetune_phase1a_report.txt")

REFERENCE_TODAY = date(2026, 8, 2)

_KNOWN_MERCHANT_SET = set(KNOWN_MERCHANTS)


class UnresolvableSpan(Exception):
    def __init__(self, label: str, text: str, reason: str):
        self.label = label
        self.text = text
        self.reason = reason
        super().__init__(f"{label} {text!r}: {reason}")


def resolve_merchant_span(text: str) -> str:
    canonical = resolve_merchant(text.strip())
    if canonical not in _KNOWN_MERCHANT_SET:
        raise UnresolvableSpan("MERCHANT", text, "not a known merchant (resolve_merchant/KNOWN_MERCHANTS gate)")
    return canonical


def resolve_category_span(text: str) -> str:
    cats = _normalize_categories([text.strip()])
    if not cats:
        raise UnresolvableSpan("CATEGORY", text, "no CATEGORY_KEYWORD_MAP / exact match")
    # A single span should map to exactly one category; if the text
    # accidentally splits into >1 (e.g. contains "and"), that's a labeling
    # artifact worth discarding rather than guessing which one is meant.
    if len(cats) != 1:
        raise UnresolvableSpan("CATEGORY", text, f"ambiguous: resolved to {cats}")
    return cats[0]


def resolve_date_span(text: str) -> tuple[str, str]:
    out, masked = _extract_dates(text.strip(), REFERENCE_TODAY)
    if "start_date" not in out or "end_date" not in out:
        raise UnresolvableSpan("DATE", text, "_extract_dates found no full range")
    # A DATE span should be fully consumed by the date parser; leftover
    # non-whitespace means the parser only matched PART of the phrase.
    if masked.strip():
        raise UnresolvableSpan("DATE", text, f"unconsumed residue: {masked.strip()!r}")
    return out["start_date"], out["end_date"]


def resolve_amount_span(text: str) -> dict:
    out, masked = _extract_amounts(text.strip())
    if not out:
        raise UnresolvableSpan("AMOUNT", text, "_extract_amounts found nothing")
    if masked.strip():
        raise UnresolvableSpan("AMOUNT", text, f"unconsumed residue: {masked.strip()!r}")
    return out


def resolve_decline_type_span(text: str) -> str:
    low = text.strip().lower()
    if low in _DECLINE_PHRASES:
        return _DECLINE_PHRASES[low]
    for phrase, label in _DECLINE_PHRASES.items():
        if phrase in low or low in phrase:
            return label
    raise UnresolvableSpan("DECLINE_TYPE", text, "no _DECLINE_PHRASES match")


def build_target(example: dict) -> dict:
    """Returns the resolved target JSON dict for one example. Raises
    UnresolvableSpan if any span can't be resolved (caller discards the
    whole example)."""
    spans = example["spans"]
    clauses_by_idx: dict[int, dict] = defaultdict(dict)
    flat_merchants: list[str] = []
    flat_exclude_merchants: list[str] = []
    flat_categories: list[str] = []
    flat_exclude_categories: list[str] = []
    flat_dates: tuple[str, str] | None = None
    flat_amounts: dict = {}
    decline_type: str | None = None

    for span in spans:
        label = span["label"]
        text = span["text"]
        clause_idx = span.get("clause")

        if label == "MERCHANT":
            value = resolve_merchant_span(text)
            if clause_idx is not None:
                clauses_by_idx[clause_idx]["merchant"] = value
            else:
                flat_merchants.append(value)
        elif label == "EXCLUDE_MERCHANT":
            flat_exclude_merchants.append(resolve_merchant_span(text))
        elif label == "CATEGORY":
            flat_categories.append(resolve_category_span(text))
        elif label == "EXCLUDE_CATEGORY":
            flat_exclude_categories.append(resolve_category_span(text))
        elif label == "DATE":
            start, end = resolve_date_span(text)
            if clause_idx is not None:
                clauses_by_idx[clause_idx]["start_date"] = start
                clauses_by_idx[clause_idx]["end_date"] = end
            else:
                flat_dates = (start, end)
        elif label == "AMOUNT":
            amt = resolve_amount_span(text)
            if clause_idx is not None:
                clauses_by_idx[clause_idx].update(amt)
            else:
                flat_amounts.update(amt)
        elif label == "DECLINE_TYPE":
            decline_type = resolve_decline_type_span(text)
        else:
            raise UnresolvableSpan(label, text, "unknown span label")

    target: dict = {
        "start_date": None, "end_date": None,
        "merchant": None, "merchants": None,
        "category": flat_categories or None,
        "transaction_type": None,
        "decline_type": decline_type,
        "min_amount": flat_amounts.get("min_amount"),
        "max_amount": flat_amounts.get("max_amount"),
        "exclude_merchants": flat_exclude_merchants or None,
        "exclude_categories": flat_exclude_categories or None,
        "clauses": None,
    }

    if flat_dates is not None:
        target["start_date"], target["end_date"] = flat_dates

    if len(flat_merchants) == 1:
        target["merchant"] = flat_merchants[0]
    elif len(flat_merchants) > 1:
        target["merchants"] = flat_merchants

    if clauses_by_idx:
        target["clauses"] = [
            {
                "merchant": c.get("merchant"),
                "start_date": c.get("start_date"),
                "end_date": c.get("end_date"),
                "min_amount": c.get("min_amount"),
                "max_amount": c.get("max_amount"),
            }
            for _, c in sorted(clauses_by_idx.items())
        ]
        # A clause-carrying result's flat fields are meaningless (mirrors
        # build_query()'s own precedence in tools/enrich_transactions.py).
        target["merchant"] = None
        target["merchants"] = None
        target["start_date"] = None
        target["end_date"] = None
        target["min_amount"] = None
        target["max_amount"] = None

    return target


def main() -> None:
    examples = [json.loads(line) for line in open(SRC_PATH, encoding="utf-8") if line.strip()]

    kept = 0
    discard_reasons: Counter[str] = Counter()
    discard_by_family: Counter[str] = Counter()
    discard_by_filter_type: Counter[str] = Counter()
    discard_by_label: Counter[str] = Counter()
    kept_by_family: Counter[str] = Counter()
    total_by_family: Counter[str] = Counter()

    with open(OUT_PATH, "w", encoding="utf-8") as out_f, \
         open(DISCARD_PATH, "w", encoding="utf-8") as discard_f:
        for ex in examples:
            total_by_family[ex["family"]] += 1
            try:
                target = build_target(ex)
            except UnresolvableSpan as exc:
                discard_reasons[f"{exc.label}: {exc.reason}"] += 1
                discard_by_family[ex["family"]] += 1
                discard_by_filter_type[ex["filter_type"]] += 1
                discard_by_label[exc.label] += 1
                discard_f.write(json.dumps({
                    "text": ex["text"], "intent": ex["intent"],
                    "family": ex["family"], "filter_type": ex["filter_type"],
                    "failed_span_label": exc.label, "failed_span_text": exc.text,
                    "reason": exc.reason,
                }, ensure_ascii=False) + "\n")
                continue

            out_f.write(json.dumps({
                "query": ex["text"],
                "intent": ex["intent"],
                "target": target,
                "family": ex["family"],
                "filter_type": ex["filter_type"],
            }, ensure_ascii=False) + "\n")
            kept += 1
            kept_by_family[ex["family"]] += 1

    total = len(examples)
    discarded = total - kept

    lines = []
    lines.append("Phase 1a relabeling report -- data/slot_training_set.jsonl -> query->JSON pairs")
    lines.append("=" * 88)
    lines.append(f"Reference date used for all relative-date resolution: {REFERENCE_TODAY.isoformat()}")
    lines.append("")
    lines.append(f"Total source examples: {total}")
    lines.append(f"Kept (fully resolved):  {kept} ({100*kept/total:.2f}%)")
    lines.append(f"Discarded:              {discarded} ({100*discarded/total:.2f}%)")
    lines.append("")
    lines.append("Discard reasons (top 30):")
    for reason, n in discard_reasons.most_common(30):
        lines.append(f"  {n:6d}  {reason}")
    lines.append("")
    lines.append("Discards by failed span label:")
    for label, n in discard_by_label.most_common():
        lines.append(f"  {n:6d}  {label}")
    lines.append("")
    lines.append("Kept/Total by family:")
    for family in sorted(total_by_family):
        k = kept_by_family.get(family, 0)
        t = total_by_family[family]
        lines.append(f"  {family:15s} {k:6d} / {t:6d} ({100*k/t:.2f}%)")
    lines.append("")
    lines.append("Discards by filter_type:")
    for ft, n in discard_by_filter_type.most_common():
        lines.append(f"  {n:6d}  {ft}")

    report = "\n".join(lines)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nWrote {kept} pairs to {OUT_PATH}")
    print(f"Wrote {discarded} discards to {DISCARD_PATH}")
    print(f"Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
