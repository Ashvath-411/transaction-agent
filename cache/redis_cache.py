"""
cache/redis_cache.py
---------------------
Three-level Redis cache for the HDFC Bank Transaction Agent.

L1 — Intent classification cache
    Key:   intent:<sha256(query_lower_stripped)>
    Value: full classify_intent() result dict
    TTL:   24 hours
    Why:   RAG (BM25 + Chroma embed) + classifier runs on every single turn
           even for identical or near-identical phrasing. Intent does not
           change based on time — "show my transactions" is always "inquire".
           Warm hit avoids one Chroma embed call + BM25 search + RRF fusion
           per turn.

L2 — Parameter extraction cache
    Key:   params:<sha256(query_lower_stripped + "|" + intent)>
    Value: serialised TransactionFilters dict (all fields JSON-safe)
    TTL:   1 hour
    Why:   Parameter extraction is a Gemini API call on every turn — the
           largest latency contributor (300–800 ms). For identical phrasings
           with the same intent, Gemini will extract the same parameters
           deterministically (temperature=0). 1-hour TTL because "today",
           "this week" etc. must resolve to fresh dates after a session
           break; within a single session they are stable.

L3 — SQL query result cache
    Key:   sql:<tool>:<sha256(canonical_filter_json)>
    Value: full tool return dict (JSON-serialised)
    TTL:   5 minutes
    Why:   DB queries are fast (~5 ms) but for frequently-repeated queries
           (e.g. "show my amazon transactions" asked multiple times in a
           session, or the same cold-start recent-transactions list fetched
           for every dispute clarify) an in-Redis hit saves a DB round trip
           entirely. 5 min TTL keeps results fresh enough that a transaction
           posted mid-session shows up without a stale cache hit.

Fault tolerance:
    Every public function wraps Redis operations in try/except. A Redis
    outage, connection timeout, or serialisation failure silently returns
    None (cache miss), and the caller falls through to the real computation.
    The agent NEVER fails because of a cache problem.

Key design:
    - All keys are namespaced: hdfc:<level>:<hash>
    - SHA-256 of the normalised input keeps keys short and collision-free
    - All values are JSON (not pickle) for inspectability and safety
    - Redis client is a module-level singleton; no per-call connect overhead
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from typing import Any, Optional

import redis
from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# TTLs (seconds)
# ---------------------------------------------------------------------------
TTL_L1_INTENT   = 60 * 60 * 24   # 24 hours
TTL_L2_PARAMS   = 60 * 60        # 1 hour
TTL_L3_SQL      = 60 * 5         # 5 minutes

# ---------------------------------------------------------------------------
# Redis connection
# ---------------------------------------------------------------------------
_REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

_client: Optional[redis.Redis] = None
_CLIENT_LOCK = threading.Lock()


def _get_client() -> Optional[redis.Redis]:
    """
    Return the module-level Redis client, creating it on first call.
    Returns None if Redis is unavailable — callers treat this as a miss.

    Thread-safe (double-checked lock), matching the other lazy singletons
    (retriever._INIT_LOCK, fast_param_extractor._INDEX_LOCK). A race here is
    benign — the worst case is a duplicate connection — but this keeps every
    lazy-init site in the codebase uniformly guarded. Behaviour is otherwise
    unchanged: on a successful connect the client is cached; while Redis is
    down _client stays None and each later call re-attempts the connection.
    """
    global _client
    if _client is not None:
        return _client
    with _CLIENT_LOCK:
        if _client is not None:
            return _client
        try:
            client = redis.from_url(
                _REDIS_URL,
                decode_responses=True,
                socket_connect_timeout=1,   # fail fast on startup
                socket_timeout=0.5,         # per-operation timeout
            )
            client.ping()
            _client = client
            log.info("Redis cache connected: %s", _REDIS_URL)
        except Exception as exc:
            log.warning("Redis unavailable (%s) — running without cache.", exc)
            _client = None
    return _client


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _sha(text: str) -> str:
    """SHA-256 hex digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_key(level: str, raw: str) -> str:
    """hdfc:<level>:<sha256(raw)>"""
    return f"hdfc:{level}:{_sha(raw)}"


def _get(key: str) -> Optional[Any]:
    client = _get_client()
    if client is None:
        return None
    try:
        raw = client.get(key)
        if raw is None:
            return None
        return json.loads(raw)
    except Exception as exc:
        log.debug("Cache GET error for key=%s: %s", key, exc)
        return None


def _set(key: str, value: Any, ttl: int) -> None:
    client = _get_client()
    if client is None:
        return
    try:
        client.setex(key, ttl, json.dumps(value, default=str))
    except Exception as exc:
        log.debug("Cache SET error for key=%s: %s", key, exc)


def _normalise_query(query: str) -> str:
    """Lowercase + strip — ensures 'Show My Transactions' == 'show my transactions'."""
    return query.lower().strip()


# ---------------------------------------------------------------------------
# L1 — Intent cache
# ---------------------------------------------------------------------------

def get_intent(query: str) -> Optional[dict]:
    """
    Return a cached classify_intent() result for this query, or None on miss.
    """
    key = _make_key("l1", _normalise_query(query))
    result = _get(key)
    if result is not None:
        log.debug("L1 HIT  intent=%s query=%r", result.get("intent"), query[:60])
    return result


def set_intent(query: str, prediction: dict) -> None:
    """
    Cache a classify_intent() result.
    Only cache DIRECT or LLM decisions — never cache CLARIFY so low-confidence
    queries are always re-evaluated (user may rephrase).
    """
    if prediction.get("decision") == "CLARIFY":
        return
    key = _make_key("l1", _normalise_query(query))
    _set(key, prediction, TTL_L1_INTENT)
    log.debug("L1 SET  intent=%s query=%r", prediction.get("intent"), query[:60])


# ---------------------------------------------------------------------------
# L2 — Parameter extraction cache
# ---------------------------------------------------------------------------

def _params_cache_input(query: str, intent: str) -> str:
    return _normalise_query(query) + "|" + intent


def get_params(query: str, intent: str) -> Optional[dict]:
    """
    Return a cached parameter extraction result (as a plain dict) for this
    (query, intent) pair, or None on miss.
    """
    key = _make_key("l2", _params_cache_input(query, intent))
    result = _get(key)
    if result is not None:
        log.debug("L2 HIT  intent=%s query=%r", intent, query[:60])
    return result


def set_params(query: str, intent: str, filters_dict: dict) -> None:
    """
    Cache a parameter extraction result. filters_dict must be JSON-safe
    (all values strings/numbers/None/lists — no dataclass instances).
    """
    key = _make_key("l2", _params_cache_input(query, intent))
    _set(key, filters_dict, TTL_L2_PARAMS)
    log.debug("L2 SET  intent=%s query=%r", intent, query[:60])


# ---------------------------------------------------------------------------
# L3 — SQL result cache
# ---------------------------------------------------------------------------

def _sql_cache_input(tool: str, filters: dict) -> str:
    """
    Canonical JSON representation of the filter dict, sorted for stability.
    Tool name is included so enrich_transactions and decline_summary_tool
    with identical filter params never collide.
    """
    # Sort keys and normalise None → null for determinism
    canonical = json.dumps(
        {"tool": tool, "filters": filters},
        sort_keys=True,
        default=str,
    )
    return canonical


def get_sql(tool: str, filters: dict) -> Optional[dict]:
    """
    Return a cached SQL tool result for this (tool, filters) combination,
    or None on miss.
    """
    key = _make_key("l3", _sql_cache_input(tool, filters))
    result = _get(key)
    if result is not None:
        log.debug("L3 HIT  tool=%s", tool)
    return result


def set_sql(tool: str, filters: dict, result: dict) -> None:
    """
    Cache a SQL tool result. Only cache successful results — never cache
    validation_error or error responses, as these may be transient.
    """
    if result.get("status") not in ("success", "future_date"):
        return
    key = _make_key("l3", _sql_cache_input(tool, filters))
    _set(key, result, TTL_L3_SQL)
    log.debug("L3 SET  tool=%s", tool)


# ---------------------------------------------------------------------------
# Cache invalidation helpers
# ---------------------------------------------------------------------------

def invalidate_sql(tool: str, filters: dict) -> None:
    """
    Explicitly invalidate a cached SQL result — e.g. after a write operation
    or when fresh data is known to be required.
    """
    client = _get_client()
    if client is None:
        return
    key = _make_key("l3", _sql_cache_input(tool, filters))
    try:
        client.delete(key)
    except Exception as exc:
        log.debug("Cache DELETE error for key=%s: %s", key, exc)


def health_check() -> dict:
    """
    Return cache connectivity status. Used by monitoring / startup checks.
    """
    client = _get_client()
    if client is None:
        return {"status": "unavailable", "url": _REDIS_URL}
    try:
        client.ping()
        info = client.info("memory")
        return {
            "status": "ok",
            "url": _REDIS_URL,
            "used_memory_human": info.get("used_memory_human"),
        }
    except Exception as exc:
        return {"status": "error", "error": str(exc)}
