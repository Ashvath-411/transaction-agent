"""
scripts/build_sft_format_h100.py

H100 variant of scripts/build_sft_format.py. Only difference: the
extraction task's system prompt is the FULL production prompt
(base_prompt.txt + parameter_extraction_prompt.txt, ~2,600 tokens), not
the shortened parameter_extraction_prompt.txt-only version the RTX 3050
script uses. That shortening existed purely because 6GB VRAM couldn't fit
the full prompt at any usable sequence length -- an H100 80GB has no such
constraint, so this restores exact production fidelity.

Everything else (tool-calling / intent-reconfirm / intent-query-only
prompts, message assembly, per-phase logic) is REUSED from
build_sft_format.py unchanged, not reimplemented -- this file only
overrides the one constant that needs to differ and points output at
separate files so the existing RTX 3050 SFT dataset
(data/qwen_finetune_sft_{train,val,test}.jsonl) is never touched.

Usage: python -m scripts.build_sft_format_h100
"""
from __future__ import annotations

import json
from pathlib import Path

import scripts.build_sft_format as base

# Restore full production fidelity: base_prompt.txt + parameter_extraction_
# prompt.txt, matching extractors/parameter_extractor.py's real
# build_system_prompt() exactly. This is the one intentional divergence
# from the RTX 3050 dataset build.
base.EXTRACTION_SYSTEM = (
    Path("prompts/base_prompt.txt").read_text(encoding="utf-8")
    + "\n\n"
    + Path("prompts/parameter_extraction_prompt.txt").read_text(encoding="utf-8")
)

OUT_FILES = {
    "train": Path("data/qwen_finetune_sft_h100_train.jsonl"),
    "val": Path("data/qwen_finetune_sft_h100_val.jsonl"),
    "test": Path("data/qwen_finetune_sft_h100_test.jsonl"),
}


def main() -> None:
    counts = {}
    for split, path in base.SPLIT_FILES.items():
        rows = [json.loads(line) for line in open(path, encoding="utf-8")]
        out_rows = []
        skipped = 0
        for row in rows:
            built = base.build_messages(row)  # uses the overridden EXTRACTION_SYSTEM above
            if built is None:
                skipped += 1
                continue
            out_rows.append(built)
        with open(OUT_FILES[split], "w", encoding="utf-8") as f:
            for r in out_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts[split] = {"written": len(out_rows), "skipped_non_terminal": skipped}
        print(f"{split}: wrote {len(out_rows)} SFT rows to {OUT_FILES[split]} "
              f"(skipped {skipped} non-terminal turns)")

    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
