"""
scripts/flag_ood_review_cases.py

Pulls the trickiest ground-truth judgment calls out of
data/qwen_ood_adversarial_eval.jsonl for manual spot-check, per the
explicit ask: don't let ground-truth correctness go unverified end to end.

Two sources, combined:
  1. Every case whose `notes` field contains the literal string "JUDGMENT
     CALL" -- these were flagged AT AUTHORING TIME (scripts/generate_ood_
     eval_set.py), not picked after the fact, specifically because the
     "correct" answer required a real interpretive decision rather than a
     mechanical lookup (21 cases).
  2. A small curated set of other gt_method="hand" cases that are non-
     obvious for a DIFFERENT reason -- not because the interpretation is
     ambiguous, but because the DESIGN DECISION itself ("what should the
     extractor do here") is worth a second opinion: invalid/unresolvable
     dates that intentionally resolve to null rather than a guess, and one
     case testing whether an unsupported concept (a field the schema can't
     represent) gets silently dropped instead of hallucinated.

Usage: python -m scripts.flag_ood_review_cases
"""
from __future__ import annotations

import json
from pathlib import Path

OOD_PATH = Path("data/qwen_ood_adversarial_eval.jsonl")
OUT_PATH = Path("data/qwen_ood_review_cases.md")

# Curated ids: non-obvious DESIGN decisions, not flagged via the JUDGMENT
# CALL string (their notes explain a firm design rationale, not an
# acknowledged ambiguity) -- but worth a human's eyes regardless, since
# "firm rationale" and "actually correct" aren't the same guarantee.
CURATED_EXTRA_IDS = [
    "date_13",  # "declines 29 feb" -- 2026 isn't a leap year, nulls expected
    "date_15",  # "flipkart txns since diwali" -- lunar-calendar date, nulls expected
    "date_17",  # "declines aug 2025 vs aug 2026" -- two-period comparison, schema can't represent it
    "date_22",  # "flipkart orders last fy" -- bare 'FY' with no year, nulls expected
    "date_26",  # "zomato orders around diwali time last year" -- doubly-unresolvable date
    "date_28",  # "netflix charge 2026/13/01" -- month=13 is invalid, nulls expected
    "conv_11",  # "same but for dad's card too" -- unsupported multi-account concept, dropped not hallucinated
    "adv_5",    # "above 5000 below 3000" -- contradictory bounds, extracted as-said not auto-fixed
    "adv_24",   # "amazon 500 to 100" -- descending range, same as-said policy
]


def main() -> None:
    cases = {c["id"]: c for c in (json.loads(l) for l in open(OOD_PATH, encoding="utf-8"))}

    judgment_ids = [cid for cid, c in cases.items() if "JUDGMENT CALL" in c["notes"]]
    combined_ids = judgment_ids + [i for i in CURATED_EXTRA_IDS if i not in judgment_ids]
    flagged = [cases[i] for i in combined_ids]

    lines = [
        "# OOD eval set -- ground-truth cases flagged for manual review",
        "",
        f"{len(flagged)} cases ({len(judgment_ids)} explicit JUDGMENT CALL + "
        f"{len(combined_ids) - len(judgment_ids)} curated design-decision cases, "
        f"out of 334 total). Please check: does the `expected` value actually "
        f"match what you'd consider correct for the `query`? If not, edit the "
        f"corresponding case in scripts/generate_ood_eval_set.py directly (search "
        f"for the case id) and re-run `python -m scripts.generate_ood_eval_set`.",
        "",
        "---",
        "",
    ]
    for c in flagged:
        lines.append(f"## `{c['id']}` ({c['category']})")
        lines.append(f"**Query:** {c['query']!r}")
        if c.get("context"):
            lines.append(f"**Context:** prior query {c['context']['prior_query']!r}, "
                          f"prior filters `{json.dumps(c['context']['prior_filters'])}`")
        lines.append(f"**Intent:** {c['intent']}")
        lines.append(f"**Expected:** `{json.dumps({k: v for k, v in c['expected'].items() if v is not None}, ensure_ascii=False)}`")
        lines.append(f"**Reasoning:** {c['notes']}")
        lines.append("")

    report = "\n".join(lines)
    OUT_PATH.write_text(report, encoding="utf-8")
    print(f"Flagged {len(flagged)} cases ({len(judgment_ids)} explicit + "
          f"{len(combined_ids) - len(judgment_ids)} curated) for review.")
    print(f"Written to {OUT_PATH}")


if __name__ == "__main__":
    main()
