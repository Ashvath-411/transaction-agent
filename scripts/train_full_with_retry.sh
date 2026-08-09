#!/usr/bin/env bash
# scripts/train_full_with_retry.sh
#
# Wraps `python -m scripts.train_qlora_qwen --full` with an auto-retry loop.
#
# Why this exists: this session's Phase 4 full-dataset training run OOM'd
# partway through (step 21/672, after a healthy ~40 minutes of smoothly
# decreasing loss -- not the earlier instability bug, a pure memory
# allocation failure) despite using the exact same config that completed
# cleanly on the smaller pilot subset. This machine's GPU (6GB) is already
# operating past its physical VRAM ceiling at the sequence lengths this
# training needs (established via a direct diagnostic earlier this
# session: 1536-token sequences already exceed 6.44GB physical VRAM and
# only work via Windows WDDM's slow shared-memory spillover) -- occasional
# OOM crashes from memory fragmentation over a ~29h run are a real,
# recurring risk on this hardware, not a one-off fluke to just retry past
# once. train_qlora_qwen.py already checkpoints every 50 steps (~2h) and
# supports resume_from_checkpoint; this wrapper is what actually uses that
# to survive an unattended overnight run instead of needing a human to
# notice each crash and manually relaunch.
#
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True is set below: a
# well-known PyTorch mitigation for exactly this kind of fragmentation-
# driven OOM in a memory-marginal regime.
#
# Usage: bash scripts/train_full_with_retry.sh

set -uo pipefail

MAX_RETRIES=15
LOG_DIR="data/qwen_lora_full_retry_logs"
mkdir -p "$LOG_DIR"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for attempt in $(seq 1 "$MAX_RETRIES"); do
    echo "=== Attempt $attempt/$MAX_RETRIES starting at $(date) ==="
    python -m scripts.train_qlora_qwen --full > "$LOG_DIR/attempt_${attempt}.log" 2>&1
    exit_code=$?
    echo "=== Attempt $attempt exited with code $exit_code at $(date) ==="

    if [ "$exit_code" -eq 0 ]; then
        echo "Training completed successfully on attempt $attempt."
        exit 0
    fi

    if [ "$attempt" -eq "$MAX_RETRIES" ]; then
        echo "Exhausted all $MAX_RETRIES attempts without success. Giving up."
        exit 1
    fi

    echo "Retrying (resume_from_checkpoint will pick up from the last saved checkpoint)..."
done
