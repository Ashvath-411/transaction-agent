import logging
import os

from dotenv import load_dotenv

log = logging.getLogger(__name__)

load_dotenv()


# Not hard-required: extractors/parameter_extractor.py constructs a
# genai.Client() at import time regardless of MODEL_BACKEND (it's also used
# as trace_runner.py's backend-agnostic token-counting proxy), so a
# sarvam-only or qwen-only setup must still be able to import this module
# without a real Gemini key. The google-genai SDK only rejects a falsy key
# at Client construction time -- a non-empty placeholder satisfies that and
# defers the real failure to the first actual Gemini call (a clear API
# error then, not a mysterious import-time crash for backends that never
# touch Gemini at all).
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    GEMINI_API_KEY = "not-configured"
    log.warning(
        "GEMINI_API_KEY not set in .env -- fine if MODEL_BACKEND is sarvam "
        "or qwen, but any Gemini call (MODEL_BACKEND=gemini, or the trace "
        "app's token-count proxy) will fail until it's filled in."
    )

# Redis URL for L1/L2/L3 cache.
# Defaults to local Redis on standard port.
# If Redis is unavailable, the cache silently degrades — the agent
# continues to function without caching, with no error raised.
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")