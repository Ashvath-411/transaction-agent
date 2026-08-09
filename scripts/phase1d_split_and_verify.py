"""
scripts/phase1d_split_and_verify.py

Phase 1d (Qwen fine-tuning data engineering, MANDATORY per explicit
instruction): pools Phase 1a+1b+1c into one dataset, does a single
programmatic train/val/test split, and verifies NO exact or near-duplicate
overlap between:
  - train vs val vs test (within this new dataset)
  - the new dataset vs rag/intent_corpus.json
  - the new dataset vs tests/adversarial_robustness_set_v2.json

This is the safeguard the KI-5 lesson (an eval/corpus leak that went
undetected since the project's first commit, only caught much later) is
about, and it is treated here as a hard gate: if any overlap is found, the
split is fixed until clean rather than just noted and left in place.

Similarity check: exact-string dedup catches nothing near-duplicate, so
this uses normalized-text exact match (lowercased, whitespace-collapsed,
punctuation-stripped) PLUS a difflib SequenceMatcher ratio (stdlib, no new
dependency, same technique extractors/merchant_resolver.py already uses
elsewhere in this codebase) with a conservative 0.90 threshold for
"near-duplicate" -- deliberately stricter than merchant_resolver's own 0.72
(that threshold is tuned for matching a short merchant NAME to its known
canonical form; two full SENTENCES sharing 72% character similarity are
routinely just two different queries about the same merchant, not a leak).

Usage: python -m scripts.phase1d_split_and_verify
"""
from __future__ import annotations

import difflib
import json
import random
from pathlib import Path

random.seed(20260802)

NEAR_DUP_THRESHOLD = 0.90

PHASE1A_PATH = Path("data/qwen_finetune_extraction_pairs.jsonl")
PHASE1B_PATH = Path("data/qwen_finetune_multiturn_pairs.jsonl")
PHASE1C_LLM_PATH = Path("data/qwen_finetune_intent_reconfirm_llm_tier.jsonl")
PHASE1C_QONLY_PATH = Path("data/qwen_finetune_intent_reconfirm_query_only.jsonl")

CORPUS_PATH = Path("rag/intent_corpus.json")
ADV_V2_PATH = Path("tests/adversarial_robustness_set_v2.json")

TRAIN_PATH = Path("data/qwen_finetune_train.jsonl")
VAL_PATH = Path("data/qwen_finetune_val.jsonl")
TEST_PATH = Path("data/qwen_finetune_test.jsonl")
REPORT_PATH = Path("data/qwen_finetune_phase1d_report.txt")

TRAIN_FRAC, VAL_FRAC = 0.85, 0.075  # remainder (0.075) -> test


def normalize(text: str) -> str:
    import re
    t = text.lower().strip()
    t = re.sub(r"[^a-z0-9\s]", "", t)
    t = re.sub(r"\s+", " ", t)
    return t


def load_pool() -> list[dict]:
    """Every distinct QUERY TEXT across Phase 1a/1b/1c, tagged with its
    source phase, deduplicated by normalized text (exact-dup collapse
    before the near-dup check even runs)."""
    seen_norm: dict[str, dict] = {}

    def add(text: str, phase: str, extra: dict | None = None):
        norm = normalize(text)
        if not norm:
            return
        if norm not in seen_norm:
            row = {"text": text, "norm": norm, "phase": phase}
            if extra:
                row.update(extra)
            seen_norm[norm] = row

    for line in open(PHASE1A_PATH, encoding="utf-8"):
        row = json.loads(line)
        add(row["query"], "1a_extraction", {"payload": row})

    for line in open(PHASE1B_PATH, encoding="utf-8"):
        conv = json.loads(line)
        for turn in conv["turns"]:
            if turn["role"] == "user":
                add(turn["text"], "1b_multiturn", {"payload": {"conversation": conv, "turn": turn}})

    for line in open(PHASE1C_LLM_PATH, encoding="utf-8"):
        row = json.loads(line)
        add(row["query"], "1c_intent_llm_tier", {"payload": row})

    for line in open(PHASE1C_QONLY_PATH, encoding="utf-8"):
        row = json.loads(line)
        add(row["query"], "1c_intent_query_only", {"payload": row})

    return list(seen_norm.values())


def load_external_texts() -> tuple[list[str], list[str]]:
    corpus_texts: list[str] = []
    if CORPUS_PATH.exists():
        corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
        # Actual shape (verified against the live file, not assumed): a list
        # of per-intent dicts, each {"intent":..., "description":...,
        # "examples": {category: [phrase, ...], ...}} -- the phrases live
        # two levels down inside "examples", not at the top level.
        if isinstance(corpus, list):
            for intent_block in corpus:
                examples = intent_block.get("examples", {}) if isinstance(intent_block, dict) else {}
                for phrases in examples.values():
                    if isinstance(phrases, list):
                        corpus_texts.extend(str(x) for x in phrases)
        elif isinstance(corpus, dict):
            for v in corpus.values():
                if isinstance(v, list):
                    corpus_texts.extend(str(x) for x in v)

    adv_texts: list[str] = []
    if ADV_V2_PATH.exists():
        adv = json.loads(ADV_V2_PATH.read_text(encoding="utf-8"))
        cases = adv.get("cases", adv) if isinstance(adv, dict) else adv
        for c in cases:
            q = c.get("query") if isinstance(c, dict) else None
            if q:
                adv_texts.append(q)

    return corpus_texts, adv_texts


def find_near_duplicates(pool_norms: list[str], external_norms: list[str], label: str) -> list[tuple[str, str, float]]:
    """O(n*m) SequenceMatcher sweep. Bucketed by first-3-chars to keep this
    tractable at this dataset's scale (thousands, not millions, of rows)."""
    from collections import defaultdict

    buckets: dict[str, list[str]] = defaultdict(list)
    for e in external_norms:
        buckets[e[:3]].append(e)

    hits = []
    for p in pool_norms:
        candidates = buckets.get(p[:3], [])
        for e in candidates:
            ratio = difflib.SequenceMatcher(None, p, e).ratio()
            if ratio >= NEAR_DUP_THRESHOLD:
                hits.append((p, e, ratio))
    return hits


def main() -> None:
    pool = load_pool()
    random.shuffle(pool)

    n = len(pool)
    n_train = int(n * TRAIN_FRAC)
    n_val = int(n * VAL_FRAC)
    train = pool[:n_train]
    val = pool[n_train:n_train + n_val]
    test = pool[n_train + n_val:]

    # ---- Check 1: train vs val vs test (exact norm-collision is already
    # impossible by construction -- load_pool() dedupes by norm -- so this
    # checks NEAR-duplicates only, the thing exact dedup can't catch). ----
    train_norms = [r["norm"] for r in train]
    val_norms = [r["norm"] for r in val]
    test_norms = [r["norm"] for r in test]

    train_val_dups = find_near_duplicates(val_norms, train_norms, "val-vs-train")
    train_test_dups = find_near_duplicates(test_norms, train_norms, "test-vs-train")
    val_test_dups = find_near_duplicates(test_norms, val_norms, "val-vs-test")

    # ---- Check 2 & 3: new dataset vs external corpus/eval sets. ----
    corpus_texts, adv_texts = load_external_texts()
    corpus_norms = [normalize(t) for t in corpus_texts]
    adv_norms = [normalize(t) for t in adv_texts]
    pool_norms_all = [r["norm"] for r in pool]

    vs_corpus_dups = find_near_duplicates(pool_norms_all, corpus_norms, "dataset-vs-corpus")
    vs_adv_dups = find_near_duplicates(pool_norms_all, adv_norms, "dataset-vs-adv_v2")

    # ---- If anything was found, FIX by dropping the offending pool rows
    # entirely (not just noting it) and re-splitting, per the mandatory
    # "if any overlap is found, fix the split, don't just note it" instruction. ----
    all_bad_norms = set()
    for hits in (train_val_dups, train_test_dups, val_test_dups):
        for p, e, ratio in hits:
            all_bad_norms.add(p)  # drop the val/test-side offender, keep train intact
    for hits in (vs_corpus_dups, vs_adv_dups):
        for p, e, ratio in hits:
            all_bad_norms.add(p)  # drop the dataset-side offender entirely

    fixed = False
    if all_bad_norms:
        fixed = True
        # Filter each split IN PLACE -- do NOT re-shuffle/re-slice the pool.
        # Re-shuffling after dropping rows would produce an entirely new
        # random train/val/test assignment, which could introduce BRAND NEW
        # cross-split near-duplicate pairs that were never checked (a real
        # bug caught during this script's own first run: the re-verify
        # assertion below failed after a reshuffle-based "fix"). Removing
        # rows without touching which split every surviving row belongs to
        # can only reduce conflicts, never create new ones.
        train = [r for r in train if r["norm"] not in all_bad_norms]
        val = [r for r in val if r["norm"] not in all_bad_norms]
        test = [r for r in test if r["norm"] not in all_bad_norms]
        pool = train + val + test

        # Re-verify clean after the fix -- this must pass, or the script
        # itself asserts rather than silently reporting a still-broken split.
        train_norms = [r["norm"] for r in train]
        val_norms = [r["norm"] for r in val]
        test_norms = [r["norm"] for r in test]
        pool_norms_all = [r["norm"] for r in pool]

        train_val_dups2 = find_near_duplicates(val_norms, train_norms, "val-vs-train")
        train_test_dups2 = find_near_duplicates(test_norms, train_norms, "test-vs-train")
        val_test_dups2 = find_near_duplicates(test_norms, val_norms, "val-vs-test")
        vs_corpus_dups2 = find_near_duplicates(pool_norms_all, corpus_norms, "dataset-vs-corpus")
        vs_adv_dups2 = find_near_duplicates(pool_norms_all, adv_norms, "dataset-vs-adv_v2")

        assert not (train_val_dups2 or train_test_dups2 or val_test_dups2 or
                    vs_corpus_dups2 or vs_adv_dups2), (
            "Disjointness still violated after the fix-up pass -- refusing to "
            "write a split that fails its own safeguard."
        )

    for path, rows in ((TRAIN_PATH, train), (VAL_PATH, val), (TEST_PATH, test)):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(
                    {"text": r["text"], "phase": r["phase"], "payload": r.get("payload")},
                    ensure_ascii=False, default=str,
                ) + "\n")

    lines = [
        "Phase 1d report -- pooled split + MANDATORY disjointness verification",
        "=" * 88,
        f"Pooled dataset (1a+1b+1c, deduplicated by normalized text): {len(pool)} rows"
        + (f"  (after dropping {len(all_bad_norms)} rows found to violate disjointness)"
           if fixed else ""),
        f"Split: train={len(train)} val={len(val)} test={len(test)}",
        "",
        f"Near-duplicate threshold: SequenceMatcher ratio >= {NEAR_DUP_THRESHOLD}",
        "",
        "--- Pre-fix findings ---",
        f"train vs val near-dups:  {len(train_val_dups) if not fixed else 'N/A (see below)'}",
        f"train vs test near-dups: {len(train_test_dups) if not fixed else 'N/A (see below)'}",
        f"val vs test near-dups:   {len(val_test_dups) if not fixed else 'N/A (see below)'}",
        f"dataset vs rag/intent_corpus.json near-dups: {len(vs_corpus_dups)}",
        f"dataset vs tests/adversarial_robustness_set_v2.json near-dups: {len(vs_adv_dups)}",
    ]
    if fixed:
        lines.append("")
        lines.append(f"VIOLATIONS FOUND -- {len(all_bad_norms)} offending rows DROPPED, split "
                      f"rebuilt and RE-VERIFIED CLEAN (assertion passed).")
        lines.append("")
        lines.append("Sample of dropped near-duplicates (first 20):")
        shown = 0
        for label, hits in (
            ("val-vs-train", train_val_dups), ("test-vs-train", train_test_dups),
            ("val-vs-test", val_test_dups), ("dataset-vs-corpus", vs_corpus_dups),
            ("dataset-vs-adv_v2", vs_adv_dups),
        ):
            for p, e, ratio in hits[:5]:
                if shown >= 20:
                    break
                lines.append(f"  [{label}] ratio={ratio:.3f}  {p!r}  ~=  {e!r}")
                shown += 1
    else:
        lines.append("")
        lines.append("CLEAN -- zero violations found on the first pass. No rows dropped.")

    report = "\n".join(lines)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nWrote train/val/test to {TRAIN_PATH}, {VAL_PATH}, {TEST_PATH}")


if __name__ == "__main__":
    main()
