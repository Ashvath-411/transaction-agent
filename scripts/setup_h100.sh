#!/usr/bin/env bash
# scripts/setup_h100.sh
#
# One-shot setup for a fresh RunPod (or similar Ubuntu + CUDA) instance to
# run scripts/train_lora_h100.py. Assumes the repo is already on the
# instance (git clone / RunPod volume / scp -- whatever you used to get it
# there) and you're running this from the repo root.
#
# Usage:
#   bash scripts/setup_h100.sh
#
# Does NOT start training -- run the smoke test yourself afterward (see
# README_H100.md) so you can watch it rather than have it kick off
# unattended on a machine you're paying $2.99/hr for.

set -euo pipefail

echo "=== GPU check ==="
nvidia-smi || { echo "nvidia-smi failed -- no GPU visible, stopping."; exit 1; }

echo "=== Python / venv ==="
python3 --version
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

echo "=== Core requirements ==="
pip install -r requirements-h100.txt

echo "=== Verifying torch sees the GPU ==="
python3 -c "
import torch
assert torch.cuda.is_available(), 'CUDA not available to torch -- check the CUDA/driver setup on this instance'
print('GPU:', torch.cuda.get_device_name(0))
print('VRAM (GB):', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
"

echo "=== Optional: FlashAttention 2 ==="
echo "Not installed automatically -- it needs a build matching this exact"
echo "torch/CUDA ABI and can take several minutes. scripts/train_lora_h100.py"
echo "falls back to PyTorch SDPA automatically if this isn't present, so"
echo "it's safe to skip. To install it:"
echo ""
echo "    pip install flash-attn --no-build-isolation"
echo ""
echo "(If that fails or hangs, just skip it -- SDPA on an H100 is still fast.)"

echo "=== Building the H100 SFT dataset (restores the full production prompt) ==="
python3 -m scripts.build_sft_format_h100

echo ""
echo "=== Setup complete. Next: ==="
echo "  source .venv/bin/activate   # if not already active"
echo "  python -m scripts.train_lora_h100 --smoke-test"
echo "  (then, once you've checked the throughput/VRAM numbers it prints)"
echo "  python -m scripts.train_lora_h100 --full"
