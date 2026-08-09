from rag.intent_classifier import classify_intent
from cache.redis_cache import get_intent, set_intent


def intent_node(query: str) -> dict:
    """
    Predict the user's intent, with L1 Redis cache.

    Cache hit:  returns the cached prediction dict immediately — no RAG call.
    Cache miss: runs classify_intent() (BM25 + Chroma embed + RRF fusion),
                then writes the result to cache before returning.

    CLARIFY results are never cached — low-confidence queries should always
    be re-evaluated in case the user rephrased.
    """
    cached = get_intent(query)
    if cached is not None:
        return cached

    prediction = classify_intent(query)
    set_intent(query, prediction)
    return prediction
