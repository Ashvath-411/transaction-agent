# Merged extraction + tool-selection prompt for fine-tuned Qwen2.5-3B — DONE

Written this session (see DECISIONS.md's Qwen wiring entry for the full
rationale). `base_prompt.txt`, `date_normalization_module.txt`,
`intent_confidence_module.txt`, and `confirmation_only_module.txt` all live
in this directory now. The ALREADY RESOLVED / STILL MISSING / CUSTOMER
MESSAGE block is NOT a static file — it's rendered per-turn by
`agents/qwen_prompt.py::render_resolved_missing_block`, per the spec that
used to live in `resolved_missing_block_template.md` (superseded by that
module's docstring + implementation).

Composition entry point: `agents/qwen_prompt.py::compose_qwen_prompt`.
Reuses `prompts/intents/{transaction,decline,dispute}_prompt.txt` for the
intent-specific section — NOT `prompts/{transaction,decline,dispute}_prompt.txt`
(those paths don't exist; see DECISIONS.md for why `agents/pipeline.py`'s
own `INTENT_PROMPT_FILES` pointing there is a pre-existing latent bug,
left unfixed since it's out of scope for this task).
