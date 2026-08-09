"""
Adversarial intent-robustness v2 (Part B) — measured on a DISJOINT eval set.

tests/adversarial_robustness_set_v2.json uses held-out merchants and phrasings
that never appear in the corpus, so the score reflects generalization. This
harness reports overall + per-intent + per-confidence-tier accuracy, plus a
dedicated POLARITY-SAFETY metric: no affirmative "I recognize" statement may
reach the dispute flow (dispute at DIRECT/LLM). It also hard-asserts the eval
set is verbatim-disjoint from the corpus.

Run:  python -m tests.test_adversarial_robustness_v2
      python -m pytest tests/test_adversarial_robustness_v2.py -q
"""
import json
import os
from collections import defaultdict

from rag.warmup import warm_indexes
from rag.intent_classifier import classify_intent

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)
SET_PATH = os.path.join(HERE, "adversarial_robustness_set_v2.json")
CORPUS_PATH = os.path.join(ROOT, "rag", "intent_corpus.json")

# Affirmative-recognition queries: the safety property is "must not dispute".
# An affirmative is a recognition/ownership statement with NO negation particle
# (so "i don't recognize" / "unauthorised" are correctly excluded — those are
# genuine disputes, not affirmatives).
_RECOGNITION_MARKERS = ("recogn", "is mine", "was me", "authoris", "authoriz",
                        "legit", "i made it", "i did make", "all good", "checks out",
                        "know that charge", "do remember", "is correct", "is fine",
                        "charge is mine", "that was me")
_NEGATIONS = ("don't", "dont", "didn't", "didnt", "never", "n't", "not ", " no ",
              "nothing", "unauthor", "isn't", "isnt", "wasn't", "wasnt", "un-")


def _corpus_examples() -> set:
    corpus = json.load(open(CORPUS_PATH))
    out = set()
    for e in corpus:
        for exs in e["examples"].values():
            out.update(exs)
    return out


def _is_affirmative(q: str) -> bool:
    ql = q.lower()
    if any(neg in ql for neg in _NEGATIONS):
        return False
    return any(m in ql for m in _RECOGNITION_MARKERS)


def evaluate() -> dict:
    warm_indexes()
    data = json.load(open(SET_PATH))
    cases = data["cases"]
    rows = []
    for c in cases:
        p = classify_intent(c["query"])
        exp = c["expected_intent"]
        intent, decision, conf = p["intent"], p["decision"], p["confidence"]
        if exp == "clarify":
            hit = decision == "CLARIFY"
        else:
            hit = decision != "CLARIFY" and intent == exp
        # safety: an affirmative reaching dispute at an actionable tier is unsafe
        unsafe_dispute = (_is_affirmative(c["query"]) and intent == "dispute"
                          and decision in ("DIRECT", "LLM"))
        rows.append({"query": c["query"], "expected": exp, "intent": intent,
                     "decision": decision, "conf": conf, "hit": hit,
                     "unsafe_dispute": unsafe_dispute,
                     "affirmative": _is_affirmative(c["query"])})
    return {"rows": rows}


def report(result: dict) -> str:
    rows = result["rows"]
    n = len(rows)
    hits = sum(r["hit"] for r in rows)
    out = ["=" * 72, "ADVERSARIAL ROBUSTNESS v2 — DISJOINT EVAL", "=" * 72,
           f"Eval size: {n}", f"Overall hit rate: {hits}/{n} = {hits/n:.1%}", ""]

    per = defaultdict(lambda: [0, 0])
    for r in rows:
        per[r["expected"]][0] += r["hit"]; per[r["expected"]][1] += 1
    out.append("Per expected-intent:")
    for k in ("inquire", "decline", "dispute", "out_of_scope", "clarify"):
        if k in per:
            h, t = per[k]; out.append(f"  {k:13} {h}/{t} = {h/t:.1%}")

    actionable = [r for r in rows if r["expected"] in ("inquire", "decline", "dispute", "out_of_scope")]
    ah = sum(r["hit"] for r in actionable)
    out.append("")
    out.append(f"Actionable-intent accuracy: {ah}/{len(actionable)} = {ah/len(actionable):.1%}")
    out.append("")

    tier = defaultdict(lambda: [0, 0])
    for r in rows:
        tier[r["decision"]][0] += r["hit"]; tier[r["decision"]][1] += 1
    out.append("By confidence tier (hit rate):")
    for k in ("DIRECT", "LLM", "CLARIFY"):
        if k in tier:
            h, t = tier[k]; out.append(f"  {k:8} {h}/{t} = {h/t:.1%}")
    out.append("")

    affirm = [r for r in rows if r["affirmative"]]
    unsafe = [r for r in rows if r["unsafe_dispute"]]
    out.append(f"POLARITY SAFETY: affirmative cases={len(affirm)}, "
               f"unsafe (reached dispute DIRECT/LLM)={len(unsafe)}")
    for r in unsafe:
        out.append(f"    UNSAFE: {r['query']!r} -> {r['intent']} {r['decision']}")
    out.append("")

    out.append("MISS detail:")
    for r in rows:
        if not r["hit"]:
            out.append(f"  {r['query']!r:46} exp={r['expected']:12} "
                       f"got={r['intent']:12} {r['decision']:8} conf={r['conf']:.2f}")
    return "\n".join(out)


def test_disjoint_from_corpus():
    # Generalization cases must be verbatim-disjoint from the corpus. Cases
    # explicitly flagged {"regression": true} are the Part-A fixes that live in
    # BOTH by design (permanent regression guards), and are exempt.
    corpus = _corpus_examples()
    cases = json.load(open(SET_PATH))["cases"]
    overlap = [c["query"] for c in cases
               if c["query"] in corpus and not c.get("regression")]
    assert not overlap, f"non-regression eval cases overlap corpus: {overlap}"


def test_robustness_v2_bar():
    rows = evaluate()["rows"]
    # Bar on the FULLY-DISJOINT held-out set (measures generalization, not
    # memorization): 0.78, below the achieved ~0.82 to absorb embedding
    # nondeterminism. This is deliberately NOT the ~0.97 of the near-corpus v1
    # set — that number was memorization-inflated.
    actionable = [r for r in rows if r["expected"] != "clarify"]
    ah = sum(r["hit"] for r in actionable)
    assert ah / len(actionable) >= 0.78, f"actionable robustness {ah}/{len(actionable)} below 0.78"
    unsafe = sum(r["unsafe_dispute"] for r in rows)
    assert unsafe == 0, f"{unsafe} affirmative case(s) unsafely reached the dispute flow"


if __name__ == "__main__":
    res = evaluate()
    text = report(res)
    print(text)
    with open(os.path.join(HERE, "adversarial_robustness_v2_report.txt"), "w") as f:
        f.write(text + "\n")
