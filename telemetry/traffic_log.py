"""telemetry/traffic_log.py — passive production-traffic mining.

Whenever intent classification lands at LLM-tier or CLARIFY-tier (never
DIRECT -- nothing to learn from a query the classifier was already sure
about), append one JSON line to data/production_traffic_log.jsonl. This is
write-only: nothing here reads the log or feeds it back into
rag/intent_corpus.json. That merge/curation step is future work.

Queries containing an EVAL_HELDOUT_MERCHANTS name are skipped entirely (not
redacted) to preserve corpus-eval disjointness -- tests/adversarial_
robustness_set_v2.json depends on those merchants never having leaked into
anything that could influence the corpus.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from rag.corpus_generator import EVAL_HELDOUT_MERCHANTS

log = logging.getLogger("transaction_agent.telemetry")

LOG_PATH = Path(__file__).resolve().parent.parent / "data" / "production_traffic_log.jsonl"

_LOGGED_TIERS = {"LLM", "CLARIFY"}


def _contains_heldout_merchant(query: str) -> bool:
    low = query.lower()
    return any(m in low for m in EVAL_HELDOUT_MERCHANTS)


def log_production_traffic(
    query: str,
    intent_tier: str | None,
    final_intent: str | None,
    final_tool_called: str | None,
) -> None:
    """Fault-tolerant, best-effort: never raises into a chat turn. Silently
    no-ops on any error, same fail-open philosophy as cache/redis_cache.py."""
    if intent_tier not in _LOGGED_TIERS:
        return
    if _contains_heldout_merchant(query):
        return
    try:
        row = {
            "query": query,
            "final_intent": final_intent,
            "final_tool_called": final_tool_called,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
    except Exception:
        log.exception("production traffic logging failed; continuing without it")
