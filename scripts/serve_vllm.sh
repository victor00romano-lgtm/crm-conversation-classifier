#!/usr/bin/env bash
# Serves Qwen3-8B (bf16) with the LoRA adapter as model "crm". Usage: bash scripts/serve_vllm.sh outputs/qlora-run1
# On the L4 (24 GB): weights ~16 GB; adjust max-model-len and gpu-memory-utilization to the KV estimate
# (python tools/kv_cache_calc.py). To save memory, serve a quantized model (AWQ) instead of bf16.
set -euo pipefail
ADAPTER="${1:-outputs/qlora-run1}"
BASE="${BASE_MODEL:-Qwen/Qwen3-8B}"

# exec: vllm replaces bash, so "kill $pid" from the sweep really kills the server (frees the GPU and port 8000)
exec .venv-vllm/bin/vllm serve "$BASE" \
  --enable-lora \
  --lora-modules crm="$ADAPTER" \
  --max-lora-rank 64 \
  --max-model-len ${MAX_MODEL_LEN:-2048} \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --port 8000 \
  ${EXTRA_ARGS:-}
