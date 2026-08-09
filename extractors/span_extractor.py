"""
Phase 5 -- local span extractor wrapper (Phase 4's fine-tuned DistilBERT
token classifier). Loaded lazily and thread-safe, same pattern as
fast_param_extractor._ensure_index() and rag.retriever.initialize().

This module ONLY finds spans + per-span confidence. It never decides what a
span MEANS -- that is entirely fast_param_extractor's job, via the same
deterministic normalizers (resolve_merchant, _extract_dates, _extract_amounts,
category/decline_type keyword maps) already used by Layer 1/2. A span the
normalizer can't make sense of is treated as unresolved, same as if the
model had never fired at all.
"""
from __future__ import annotations

import threading
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent.parent / "data" / "span_extractor_model"

_model = None
_tokenizer = None
_id2label: dict[int, str] | None = None
_lock = threading.Lock()
_load_failed = False


def _ensure_model() -> bool:
    """Returns True if the model is loaded and usable, False if unavailable
    (missing directory, load error) -- callers must treat False as
    'no span extractor available' and fall through to their existing
    behavior (defer to Gemini), never raise."""
    global _model, _tokenizer, _id2label, _load_failed
    if _model is not None:
        return True
    if _load_failed:
        return False
    with _lock:
        if _model is not None:
            return True
        if _load_failed:
            return False
        try:
            import torch  # noqa: F401
            from transformers import AutoTokenizer, AutoModelForTokenClassification

            if not MODEL_DIR.exists():
                _load_failed = True
                return False

            tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
            model = AutoModelForTokenClassification.from_pretrained(str(MODEL_DIR))
            model = model.to("cpu")
            model.eval()
            # id2label MUST come from the model's own config (what
            # save_pretrained actually wrote, and what the classification
            # head's output indices are really keyed against) -- NOT from
            # label_map.json, which independently enumerates the same labels
            # in a different order (grouped by entity vs. alphabetical B-/I-)
            # and silently produces coherent-looking-but-wrong decodes for
            # every id that lands on a different label under the two orderings.
            id2label = {int(k): v for k, v in model.config.id2label.items()}

            _tokenizer = tokenizer
            _model = model
            _id2label = id2label
            return True
        except Exception:
            import logging
            logging.getLogger(__name__).exception("span_extractor: model load failed")
            _load_failed = True
            return False


def extract_spans(query: str) -> list[dict]:
    """BIO-decode the model's predictions into spans.

    Returns [{"start", "end", "label", "text", "confidence"}], where
    confidence is the MINIMUM per-token softmax probability across the
    span's tokens (conservative on purpose -- one weak sub-word token drags
    the whole span down rather than being smoothed away by an average).

    Returns [] if the model isn't available or the query fails to process --
    never raises, since every caller must be able to fall through to
    existing (pre-Phase-5) behavior unconditionally.
    """
    if not _ensure_model():
        return []

    try:
        import torch

        enc = _tokenizer(
            query, return_tensors="pt", return_offsets_mapping=True,
            truncation=True, max_length=48,
        )
        offsets = enc.pop("offset_mapping")[0].tolist()
        with torch.no_grad():
            out = _model(**enc)
        probs = torch.softmax(out.logits[0], dim=-1)
        pred_ids = probs.argmax(dim=-1).tolist()
        pred_labels = [_id2label.get(i, "O") for i in pred_ids]

        raw_spans: list[dict] = []
        current: dict | None = None
        for i, (label, (start, end)) in enumerate(zip(pred_labels, offsets)):
            if start == end:
                continue  # special/padding token
            conf = probs[i, pred_ids[i]].item()
            if label.startswith("B-"):
                if current:
                    raw_spans.append(current)
                current = {"start": start, "end": end, "label": label[2:], "confs": [conf]}
            elif label.startswith("I-") and current and current["label"] == label[2:]:
                current["end"] = end
                current["confs"].append(conf)
            elif label.startswith("I-"):
                # Dangling I- with no open span of that type (no preceding
                # B- of the same label -- observed e.g. for a DATE phrase
                # occupying the very start of the query, "june 2025", where
                # the model never emits a B-DATE token at all). Strict BIO
                # decoding would silently drop these tokens entirely; treat
                # a dangling I- as opening a new span, same as B-, rather
                # than losing a real, high-confidence prediction.
                if current:
                    raw_spans.append(current)
                current = {"start": start, "end": end, "label": label[2:], "confs": [conf]}
            else:
                if current:
                    raw_spans.append(current)
                current = None
        if current:
            raw_spans.append(current)

        return [
            {
                "start": s["start"], "end": s["end"], "label": s["label"],
                "text": query[s["start"]:s["end"]],
                "confidence": min(s["confs"]),
            }
            for s in raw_spans
        ]
    except Exception:
        import logging
        logging.getLogger(__name__).exception("span_extractor: inference failed")
        return []
    