"""
rag/corpus_generator.py — systematic, COMBINATORIAL corpus generation.

Instead of hand-writing one-off examples, each intent is defined as a set of
phrase TEMPLATES with slots ({merchant}, {timeframe}, {amount}, {category}),
expanded over controlled slot vocabularies across an explicit coverage matrix:

    polarity            affirmative vs negative  (the Part-A gap: "I recognize"
                        must NOT route to dispute, only "I don't recognize" does)
    register            formal vs informal/colloquial
    form                statement vs question
    typos               a deterministic misspelling pass over a subset

Labels are correct BY CONSTRUCTION: the template's intent is the label, so a
paraphrase can never silently flip polarity/intent (the specific risk called
out for blind LLM generation). Disjointness from the eval set is also by
construction — the generator draws merchants/phrasings from CORPUS_* pools;
tests/adversarial_robustness_set_v2.json draws from a HELD-OUT pool that never
appears here (see EVAL_HELDOUT_MERCHANTS below, asserted disjoint).

Run:  python -m rag.corpus_generator            # regenerate + merge into corpus
      python -m rag.corpus_generator --dry-run  # print counts only
Then: python -m rag.build_index
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

CORPUS_PATH = Path(__file__).resolve().parent / "intent_corpus.json"

# ── Slot vocabularies used to BUILD the corpus (eval uses a disjoint set) ─────
CORPUS_MERCHANTS = [
    "amazon", "amazon pay", "swiggy", "flipkart", "netflix", "uber", "zomato",
]
# Held out ONLY for the eval set — must never be generated into the corpus.
EVAL_HELDOUT_MERCHANTS = [
    "myntra", "paytm", "rapido", "big basket", "ola", "cred", "bookmyshow",
]

CORPUS_TIMEFRAMES = ["today", "last week", "this month", "last month", "in june"]
CORPUS_CATEGORIES = ["food", "travel", "fuel", "shopping", "groceries"]
CORPUS_AMOUNTS = ["over 1000", "under 500", "above 2000"]


def _typo(s: str) -> str:
    """Deterministic light misspelling: drop apostrophes, swap a couple of
    common transposition/omission patterns. Produces realistic terse typos."""
    out = s.replace("'", "")
    repl = {
        "recognize": "recognonize", "recognise": "reconise",
        "transaction": "transacton", "payment": "paymnt",
        "declined": "declined", "because": "becuse", "you": "u",
        "please": "plz", "transactions": "txns",
    }
    for a, b in repl.items():
        if a in out:
            out = out.replace(a, b, 1)
            break
    return out


def _expand(templates, slots, limit_per_template=None):
    """Cartesian-ish expansion: each template filled over the relevant slot
    lists. Only slots referenced by a template are iterated."""
    import itertools
    results = []
    for tmpl in templates:
        keys = [k for k in ("merchant", "timeframe", "category", "amount") if "{" + k + "}" in tmpl]
        if not keys:
            results.append(tmpl)
            continue
        pools = [slots[k] for k in keys]
        combos = list(itertools.product(*pools))
        if limit_per_template:
            combos = combos[:limit_per_template]
        for combo in combos:
            results.append(tmpl.format(**dict(zip(keys, combo))))
    return results


def generate() -> dict[str, list[str]]:
    slots = {
        "merchant": CORPUS_MERCHANTS,
        "timeframe": CORPUS_TIMEFRAMES,
        "category": CORPUS_CATEGORIES,
        "amount": CORPUS_AMOUNTS,
    }

    # ── INQUIRE (affirmative "show me" intent) ──────────────────────────────
    inquire_t = [
        "show my {merchant} transactions", "show my {merchant} payments {timeframe}",
        "what did i spend on {category}", "how much did i spend on {category} {timeframe}",
        "my {category} spending {timeframe}", "transactions {timeframe}",
        "{merchant} charges {timeframe}", "list my {category} purchases",
        "show transactions {amount}", "what are my {merchant} payments",
        "how much on {category}", "did i spend anything {timeframe}",
        # v2 e2e-resolution baseline (2026-07-27): formal/full-sentence register
        # ("Please show me...") scored borderline-CLARIFY confidence even for a
        # single clean merchant filter -- the existing templates above are all
        # terse/colloquial ("show my X transactions"), with no full-sentence,
        # polite-register phrasing to anchor against. This closes that register
        # gap without touching merchant/date/amount vocabulary.
        "please show me my {merchant} transactions", "please show me my {merchant} payments",
        "please show me my transactions {timeframe}", "please show me transactions {amount}",
        "i would like to see my {merchant} transactions", "i would like to see my {category} spending",
        "could you show me my {merchant} charges",
    ]
    inquire = _expand(inquire_t, slots, limit_per_template=4)

    # ── DECLINE ─────────────────────────────────────────────────────────────
    decline_t = [
        "why was my {merchant} payment declined", "{merchant} payment failed",
        "why did my {merchant} charge fail", "my {merchant} card got declined",
        "why was my {category} payment rejected", "{merchant} transaction {timeframe} failed",
        "declined {merchant} payments", "show declined transactions {timeframe}",
        "why couldnt i pay at {merchant}", "my payment to {merchant} didnt go through",
        "card declined {timeframe}", "failed payments {amount}",
        # v2 e2e-resolution baseline (2026-07-27): bare noun-list-request register
        # ("{merchant} declines {timeframe}", "declines {timeframe}") scored
        # borderline and sometimes misclassified as inquire -- existing templates
        # above are all narrative ("why was X declined", "X payment failed"),
        # with no bare noun-phrase form matching how a customer lists filtered
        # results (mirrors inquire's own terse "{merchant} charges {timeframe}"
        # shape, just for decline). Also adds the please/formal register, same
        # gap as inquire above.
        "{merchant} declines {timeframe}", "declines {timeframe}", "any declines {timeframe}",
        "please show me my declined {merchant} payments", "please show me declines {amount}",
        "i would like to see my {merchant} declines",
    ]
    # Merchant-agnostic decline patterns (payment-rejection language, no merchant).
    # Formal register, deliberately distinct from the eval's colloquial
    # "bounced / knocked back / gets refused" phrasings.
    decline_agnostic = [
        "my payment was rejected", "the transaction didn't complete",
        "the payment couldn't be processed", "the purchase didn't go through",
        "my card was declined at the till", "the transaction was unsuccessful",
        "my payment attempt failed", "why do my payments keep failing",
        "my card isn't being accepted", "the payment did not succeed",
        "my transaction was rejected", "i keep getting payment errors",
        "the card was not accepted", "my payment was unsuccessful again",
    ]
    decline = _expand(decline_t, slots, limit_per_template=4) + decline_agnostic

    # ── DISPUTE (NEGATIVE polarity only) ────────────────────────────────────
    dispute_t = [
        "i don't recognize the {merchant} charge", "the {merchant} transaction isn't mine",
        "i didn't make the {merchant} payment {timeframe}", "the {merchant} charge {timeframe} wasn't me",
        "dispute the {merchant} charge", "report the {merchant} charge as fraud",
        "i never authorized the {merchant} payment", "the {merchant} transaction {amount} isn't mine",
        "i don't recognize a {category} charge", "someone used my card at {merchant}",
        "i want to dispute the {merchant} transaction {timeframe}",
        "the {merchant} charge is fraudulent",
        # v2 e2e-resolution baseline (2026-07-27): casual "wanna dispute" register
        # scored borderline-CLARIFY -- closes the same register gap as inquire/
        # decline above, for dispute's own opening phrasing.
        "wanna dispute the {merchant} charge", "i wanna dispute the {merchant} charge",
    ]
    # Merchant-AGNOSTIC dispute patterns: the intent is carried by the action
    # words, not a merchant token, so a query naming a merchant the corpus has
    # never seen still matches on "not mine" / "flag this charge" / "never made
    # this". This is what lets held-out-merchant disputes clear the retrieval
    # floor instead of scoring like noise.
    # NOTE: kept deliberately distinct in wording from the v2 eval set (which
    # uses colloquial "not mine" / "no clue" / "stranger to me" phrasings); these
    # are the formal register of the same pattern class, so the eval measures
    # generalization across register, not memorization.
    dispute_agnostic = [
        "i didn't authorise this payment", "this payment was not authorised by me",
        "this is an unrecognised charge", "there's a charge here i never approved",
        "i'd like to dispute this transaction", "open a dispute for this charge",
        "raise a chargeback for this transaction", "i want to report this as fraud",
        "this looks like fraud on my card", "i suspect this transaction is fraudulent",
        "this debit was not authorised", "i did not approve this transaction",
        "please investigate this charge i don't recognise",
        "there is an unauthorised transaction on my account",
    ]
    dispute = _expand(dispute_t, slots, limit_per_template=4) + dispute_agnostic

    # ── OUT_OF_SCOPE / ACKNOWLEDGEMENT (AFFIRMATIVE polarity) ───────────────
    # These are the polarity counterweight: a fresh affirmative recognition/
    # ownership statement is NOT a dispute and needs no data action.
    ack_t = [
        "i recognize the {merchant} charge", "the {merchant} transaction is mine",
        "yes i made the {merchant} payment", "i do recognize this {merchant} charge",
        "that {merchant} charge is fine", "that was me at {merchant}",
        "i recognise the {merchant} transaction {timeframe}", "the {merchant} payment is correct",
        "yes that {merchant} charge is mine", "i authorized the {merchant} payment",
        "i remember the {merchant} charge", "that {category} charge is mine",
    ]
    ack = _expand(ack_t, slots, limit_per_template=4)

    out = {"inquire": inquire, "decline": decline, "dispute": dispute, "out_of_scope_ack": ack}

    # ── Typo pass: add a misspelled variant for ~1/3 of each list ───────────
    for key in list(out.keys()):
        base = out[key]
        typos = []
        for i, ex in enumerate(base):
            if i % 3 == 0:
                t = _typo(ex)
                if t != ex:
                    typos.append(t)
        out[key] = base + typos

    # Dedupe, and hard-assert no held-out eval merchant leaked in.
    for key in out:
        out[key] = sorted(set(out[key]))
        for ex in out[key]:
            for m in EVAL_HELDOUT_MERCHANTS:
                assert m not in ex, f"eval-holdout merchant {m!r} leaked into corpus: {ex!r}"
    return out


# The groups this generator owns; overwritten on every run (idempotent).
_GENERATED_GROUPS = {"generated_combinatorial", "generated_acknowledgement"}

_MAPPING = {
    "inquire": ("inquire", "generated_combinatorial"),
    "decline": ("decline", "generated_combinatorial"),
    "dispute": ("dispute", "generated_combinatorial"),
    "out_of_scope_ack": ("out_of_scope", "generated_acknowledgement"),
}


def merge_into_corpus(generated: dict[str, list[str]]) -> int:
    corpus = json.loads(CORPUS_PATH.read_text())
    by_intent = {e["intent"]: e for e in corpus}

    # Every example already in the corpus EXCEPT this generator's own groups,
    # so a generated line that duplicates a hand-written one is dropped (the
    # index build rejects duplicates) and re-runs stay idempotent.
    existing: set[str] = set()
    for e in corpus:
        for group, exs in e["examples"].items():
            if group in _GENERATED_GROUPS:
                continue
            existing.update(exs)

    added = 0
    for gkey, (intent, group) in _MAPPING.items():
        deduped = [ex for ex in generated[gkey] if ex not in existing]
        by_intent[intent]["examples"][group] = deduped
        existing.update(deduped)   # prevent a dup between two generated groups
        added += len(deduped)
    CORPUS_PATH.write_text(json.dumps(corpus, indent=2, ensure_ascii=False) + "\n")
    return added


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    gen = generate()
    print("Generated per group:")
    for k, v in gen.items():
        print(f"  {k:20} {len(v)}")
    total = sum(len(v) for v in gen.values())
    print(f"  TOTAL generated: {total}")
    if not args.dry_run:
        added = merge_into_corpus(gen)
        print(f"Merged {added} examples into {CORPUS_PATH.name}")
