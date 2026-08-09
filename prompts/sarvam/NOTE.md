# Why this folder is empty

Sarvam-105B does not have — and never had — a standalone static prompt
file. Its tool-selection prompt is composed at runtime from
`prompts/base_prompt.txt` plus exactly one file from `prompts/intents/`
(whichever the deterministic pipeline resolved as the current turn's
intent), via `build_composed_prompt()` / `get_prompt_parts()` in
`agents/pipeline.py`. `get_dynamic_instruction()` returns that composed
string untouched for every backend except the (retired) old small-model
patch path — Sarvam always got it byte-for-byte as-is.

This matches the old repo (`transaction_agent`) exactly: same
`agents/pipeline.py` composition logic, same `base_prompt.txt` +
`prompts/intents/*.txt` inputs, unchanged. Per the migration brief,
Sarvam's prompt is being kept EXACTLY as it was — do not add a static file
here that would drift from the real code path in `agents/pipeline.py`.

If you need to see what Sarvam actually receives for a given turn, read
`agents/pipeline.py::build_composed_prompt` / `get_dynamic_instruction`
directly, or set `TRACE_RESPONSE=1` and inspect the trace's prompt fields
— don't reconstruct it by hand here.
