"""
rag/warmup.py — eagerly build every lazily-initialized retrieval/extraction
index ONCE, single-threaded, at process startup.

This closes the P1 race window: the thread-safe locks in retriever.initialize()
and fast_param_extractor._ensure_index() make concurrent cold builds correct,
but warming everything before the server accepts traffic means the very first
real requests never pay the build cost or contend on the lock at all.

Safe to call more than once (each underlying build is idempotent) and safe to
fail soft — a warmup error is logged, and the normal lazy path still runs.
"""

from __future__ import annotations

import logging
import time

log = logging.getLogger(__name__)


def warm_indexes() -> None:
    started = time.perf_counter()
    try:
        from rag.embeddings import generate_embedding
        from rag.retriever import initialize
        from extractors.fast_param_extractor import _ensure_index

        generate_embedding("warmup")   # load the SentenceTransformer weights
        initialize()                    # BM25 + Chroma collection
        _ensure_index()                 # Layer-2 merchant/category embeddings

        log.info("Index warmup complete in %.3fs", time.perf_counter() - started)
    except Exception:
        log.exception("Index warmup failed; falling back to lazy init on first use")
