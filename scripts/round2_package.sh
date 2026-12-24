#!/usr/bin/env bash
# Runs on the PC (WSL), from the project root. Writes outputs/round2.tgz to upload to the instance. Does not include .env.
set -euo pipefail
n=$(grep -c . data/training_alvo_100_revisado.jsonl)
[ "$n" -eq 100 ] || { echo "Reviewed: $n of 100. Finish the review before packaging."; exit 1; }
A=l4_dump/qlora-qwen3-4b
mkdir -p outputs
tar czf outputs/round2.tgz \
  --transform "s,^$A,adapters/qlora-qwen3-4b," \
  config.yaml src/common.py src/06_qlora_sft.py src/07_eval_harness.py \
  tools/build_round2.py tools/summarize_round2.py scripts/round2.sh \
  data/training_alvo_100_revisado.jsonl data/train_labeled.jsonl data/gold.jsonl data/gold_final_150.jsonl \
  $A/adapter_config.json $A/adapter_model.safetensors
ls -lh outputs/round2.tgz
