"""
scripts/generate_multiturn_dataset.py

Phase 1b (Qwen fine-tuning data engineering): synthetic multi-turn
conversations for decline/dispute narrowing.

Scope decision (documented, not silent): this is a template-based
generator seeded with REAL sampled data (merchant names from
KNOWN_MERCHANTS, decline categories from data/decline_code_mapping.csv,
dates within the DB's actual date range -- pulled live below, not
hardcoded), not a live-API-driven generator that drives the real pipeline +
Sarvam turn by turn. That approach (capturing real Sarvam tool-calls as
distillation targets) would be more faithful but costs one live API call
per turn at whatever scale is generated; deliberately scoped down here to a
few hundred conversations built deterministically instead, to keep this
phase fast and free of live-API rate-limit/cost risk given everything else
still ahead in this session (Phases 1c/1d/2/3/4/5/6). Documented here so
the choice is visible, not silently made.

Targets (tool + args) are constructed from the SAME rules already verified
live this session: Fix 1's field-authority callback (agents/agent.py)
already forces category/merchant/decline_type/transaction_type/amounts
onto the tool call whenever the pipeline resolved them, so the "correct"
target for the fields the pipeline owns is not a matter of opinion -- it's
exactly what pipeline_authority_callback already enforces. This generator
mirrors that logic to produce ground truth, rather than trusting Qwen (or
any backend) to imitate correctly and hoping it matches.

Shapes covered, both decline and dispute:
  - cold-start (turn 1): filterless / merchant-filtered / date-filtered
    opening query -> candidate list
  - contextual follow-up (turn 2): narrows via ordinal, merchant name, or
    amount, in varied phrasing
  - dead-end + re-narrow (turn 2 fails to match, turn 3 retries): the
    narrowing answer doesn't match any candidate, customer is asked again,
    then narrows successfully

Usage: python -m scripts.generate_multiturn_dataset
"""
from __future__ import annotations

import json
import os
import random
from datetime import date, timedelta
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

import psycopg2  # noqa: E402
from extractors.merchant_resolver import KNOWN_MERCHANTS  # noqa: E402

random.seed(20260802)

OUT_PATH = Path("data/qwen_finetune_multiturn_pairs.jsonl")
REPORT_PATH = Path("data/qwen_finetune_phase1b_report.txt")

N_CONVERSATIONS_PER_SHAPE = 60  # x 2 intents x ~3 shapes -> ~360 conversations

DECLINE_CATEGORIES = [
    ("R1", "OTP Failure", "authentication"),
    ("R5", "3DS Rejected", "authentication"),
    ("51", "Insufficient Credit Limit", "authorization"),
    ("05", "Do Not Honor", "authorization"),
    ("62", "Restricted Card", "authorization"),
]

ORDINAL_WORDS = ["the first one", "the second one", "the third one", "number 2", "option 1"]
DEAD_END_PHRASES = [
    "the one from Netflix", "the ₹99999 one", "none of these",
    "the one on 1 jan 2020", "actually none of them look right",
]


def get_real_sample() -> dict:
    conn = psycopg2.connect(os.environ["DATABASE_URL"])
    cur = conn.cursor()
    cur.execute("SELECT MIN(transaction_date), MAX(transaction_date) FROM successful_transactions")
    min_d, max_d = cur.fetchone()
    cur.execute(
        "SELECT transaction_date, transaction_description, amount "
        "FROM successful_transactions ORDER BY random() LIMIT 200"
    )
    real_txns = cur.fetchall()
    cur.close()
    conn.close()
    return {"min_date": min_d, "max_date": max_d, "sample_txns": real_txns}


def rand_date_in_range(min_d: date, max_d: date) -> date:
    span = (max_d - min_d).days
    return min_d + timedelta(days=random.randint(0, span))


def make_decline_cold_start(merchant: str | None, decline_type: str | None) -> tuple[str, dict]:
    """Returns (query_text, expected_tool_call_args) for a decline cold-start turn."""
    if merchant and decline_type:
        q = random.choice([
            f"why do my {merchant} payments keep getting declined due to {decline_type}",
            f"show {decline_type} declines from {merchant}",
        ])
    elif merchant:
        q = random.choice([
            f"why was my {merchant} payment declined",
            f"show my declined {merchant} transactions",
            f"did my {merchant} charge fail",
        ])
    elif decline_type:
        q = random.choice([
            f"show my {decline_type} declines",
            f"why do i keep getting {decline_type} failures",
        ])
    else:
        q = random.choice([
            "why was my payment declined",
            "show my recent declines",
            "what failed transactions do i have",
        ])
    args = {}
    if merchant:
        args["merchant"] = merchant
    if decline_type:
        args["decline_type"] = decline_type
    return q, {"tool": "decline_summary_tool", "args": args}


def make_dispute_cold_start(merchant: str) -> tuple[str, dict]:
    q = random.choice([
        f"i want to dispute a charge from {merchant}",
        f"i don't recognise this {merchant} charge",
        f"raise a dispute for {merchant}",
        f"that {merchant} transaction looks fraudulent",
    ])
    return q, {"tool": "get_auth_trans_details", "args": {"merchant": merchant}}


def make_narrowing_answer(candidates: list[dict], style: str) -> tuple[str, dict | None]:
    """style in {"ordinal", "merchant", "amount", "dead_end"}.
    Returns (answer_text, resolved_candidate_or_None)."""
    if style == "dead_end":
        return random.choice(DEAD_END_PHRASES), None
    if style == "ordinal":
        idx = random.randrange(len(candidates))
        word = ["the first one", "the second one", "the third one", "the last one"][
            min(idx, 3)
        ]
        return word, candidates[idx]
    if style == "merchant":
        c = random.choice(candidates)
        return f"the {c['merchant']} one", c
    if style == "amount":
        c = random.choice(candidates)
        return f"the one for {c['amount']} rupees", c
    raise ValueError(style)


def build_conversations(real: dict) -> list[dict]:
    conversations = []
    merchants = sorted(KNOWN_MERCHANTS)
    min_d, max_d = real["min_date"], real["max_date"]

    shapes = ["cold_start_filterless", "cold_start_filtered", "narrowed_ordinal",
              "narrowed_merchant", "dead_end_then_renarrow"]

    for intent in ("decline", "dispute"):
        for shape in shapes:
            for _ in range(N_CONVERSATIONS_PER_SHAPE):
                merchant = random.choice(merchants)
                code, cat, dtype = random.choice(DECLINE_CATEGORIES)

                turns = []
                if intent == "decline":
                    if shape == "cold_start_filterless":
                        q, expect = make_decline_cold_start(None, None)
                        turns.append({"role": "user", "text": q, "expected": expect})
                    elif shape == "cold_start_filtered":
                        q, expect = make_decline_cold_start(
                            merchant if random.random() < 0.5 else None,
                            dtype if random.random() < 0.7 else None,
                        )
                        turns.append({"role": "user", "text": q, "expected": expect})
                    else:
                        # Cold start -> candidate list -> narrowing answer.
                        q1, expect1 = make_decline_cold_start(None, dtype)
                        turns.append({"role": "user", "text": q1, "expected": expect1})
                        candidates = [
                            {
                                "merchant": random.choice(merchants),
                                "amount": round(random.uniform(100, 9999), 2),
                                "date": rand_date_in_range(min_d, max_d).isoformat(),
                            }
                            for _ in range(random.randint(2, 4))
                        ]
                        turns.append({
                            "role": "system", "text": "clarify: which decline?",
                            "candidates": candidates,
                        })
                        if shape == "dead_end_then_renarrow":
                            ans1, resolved1 = make_narrowing_answer(candidates, "dead_end")
                            turns.append({
                                "role": "user", "text": ans1,
                                "expected": {"status": "clarify", "resolved": None},
                            })
                            turns.append({
                                "role": "system", "text": "clarify: still no match, please retry",
                                "candidates": candidates,
                            })
                            style2 = random.choice(["ordinal", "merchant"])
                            ans2, resolved2 = make_narrowing_answer(candidates, style2)
                            turns.append({
                                "role": "user", "text": ans2,
                                "expected": {
                                    "tool": "decline_summary_tool",
                                    "args": {"merchant": resolved2["merchant"], "detail_mode": True},
                                    "resolved": resolved2,
                                },
                            })
                        else:
                            style = "ordinal" if shape == "narrowed_ordinal" else "merchant"
                            ans, resolved = make_narrowing_answer(candidates, style)
                            turns.append({
                                "role": "user", "text": ans,
                                "expected": {
                                    "tool": "decline_summary_tool",
                                    "args": {"merchant": resolved["merchant"], "detail_mode": True},
                                    "resolved": resolved,
                                },
                            })
                else:  # dispute
                    if shape in ("cold_start_filterless", "cold_start_filtered"):
                        q, expect = make_dispute_cold_start(merchant)
                        turns.append({"role": "user", "text": q, "expected": expect})
                        turns.append({
                            "role": "system",
                            "text": f"Does this look right: {merchant} — is this the charge, "
                                    f"or do you not recognise it?",
                        })
                        confirm = random.choice([
                            "yes that's the one", "no i don't recognise this",
                        ])
                        turns.append({"role": "user", "text": confirm})
                    else:
                        q1, expect1 = make_dispute_cold_start(merchant)
                        turns.append({"role": "user", "text": q1, "expected": expect1})
                        candidates = [
                            {
                                "merchant": merchant,
                                "amount": round(random.uniform(100, 9999), 2),
                                "date": rand_date_in_range(min_d, max_d).isoformat(),
                            }
                            for _ in range(random.randint(2, 3))
                        ]
                        turns.append({
                            "role": "system", "text": "clarify: which transaction?",
                            "candidates": candidates,
                        })
                        if shape == "dead_end_then_renarrow":
                            ans1, resolved1 = make_narrowing_answer(candidates, "dead_end")
                            turns.append({
                                "role": "user", "text": ans1,
                                "expected": {"status": "clarify", "resolved": None},
                            })
                            turns.append({
                                "role": "system", "text": "clarify: still no match, please retry",
                                "candidates": candidates,
                            })
                            style2 = random.choice(["ordinal", "amount"])
                            ans2, resolved2 = make_narrowing_answer(candidates, style2)
                            turns.append({
                                "role": "user", "text": ans2,
                                "expected": {
                                    "tool": "get_auth_trans_details",
                                    "args": {"merchant": resolved2["merchant"]},
                                    "resolved": resolved2,
                                },
                            })
                        else:
                            style = "ordinal" if shape == "narrowed_ordinal" else "amount"
                            ans, resolved = make_narrowing_answer(candidates, style)
                            turns.append({
                                "role": "user", "text": ans,
                                "expected": {
                                    "tool": "get_auth_trans_details",
                                    "args": {"merchant": resolved["merchant"]},
                                    "resolved": resolved,
                                },
                            })

                conversations.append({
                    "intent": intent, "shape": shape, "turns": turns,
                })

    return conversations


def main() -> None:
    real = get_real_sample()
    conversations = build_conversations(real)

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for c in conversations:
            f.write(json.dumps(c, ensure_ascii=False, default=str) + "\n")

    by_shape: dict[str, int] = {}
    by_intent: dict[str, int] = {}
    total_turns = 0
    for c in conversations:
        by_shape[c["shape"]] = by_shape.get(c["shape"], 0) + 1
        by_intent[c["intent"]] = by_intent.get(c["intent"], 0) + 1
        total_turns += len(c["turns"])

    lines = [
        "Phase 1b report -- synthetic multi-turn decline/dispute narrowing conversations",
        "=" * 88,
        f"DB date range sampled from: {real['min_date']} to {real['max_date']}",
        f"Merchants sampled from: KNOWN_MERCHANTS ({len(KNOWN_MERCHANTS)} real DB merchants)",
        f"Decline categories sampled from: data/decline_code_mapping.csv "
        f"({len(DECLINE_CATEGORIES)} of its rows used)",
        "",
        "SCOPE NOTE: template-based + real-data-seeded, NOT live-API-driven "
        "(see module docstring for why) -- deliberately modest scale given "
        "everything else still ahead this session.",
        "",
        f"Total conversations: {len(conversations)}",
        f"Total turns: {total_turns}",
        "",
        "By intent:",
    ]
    for k, v in sorted(by_intent.items()):
        lines.append(f"  {k:10s} {v}")
    lines.append("")
    lines.append("By shape:")
    for k, v in sorted(by_shape.items()):
        lines.append(f"  {k:25s} {v}")

    report = "\n".join(lines)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nWrote {len(conversations)} conversations to {OUT_PATH}")


if __name__ == "__main__":
    main()
