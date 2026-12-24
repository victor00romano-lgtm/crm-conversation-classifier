#!/usr/bin/env bash
# Size curve: trains, serves on vLLM, evaluates on gold and measures cost for 1.7B, 4B and 8B (optionally fp8).
# Run first with SIZES="Qwen/Qwen3-4B" to check the pipeline, and read each step.
#
# Usage (from the project root, on the L4, with .venv and .venv-vllm created by scripts/setup_l4.sh):
#   bash scripts/run_size_sweep.sh
#   SIZES="Qwen/Qwen3-4B" bash scripts/run_size_sweep.sh        # one size only
#   FP8=1 bash scripts/run_size_sweep.sh                         # shortcut: adds the fp8w variant
#   VARIANTS="bf16 fp8w kvfp8 fp8w-kvfp8" bash scripts/run_size_sweep.sh   # compares quantizations of the SAME adapter
#     bf16 = reference | fp8w = --quantization fp8 (weights, online, no calibration) | kvfp8 = --kv-cache-dtype fp8
#     (the KV cache only exists at inference). Then: python tools/compare_variants.py --tag <tag>
#   GPU_MON=0 turns off the nvidia-smi log (default: outputs/gpu_monitor.csv, 1 sample every 2 s)
#   EPOCHS=2 bash scripts/run_size_sweep.sh
# Before: config.yaml with gate.min_macro_f1 and gate.min_json_valid set,
# data/train_labeled.jsonl and data/gold.jsonl ready. Resumable: skips training if outputs/qlora-<tag>/adapter_model.safetensors exists.
set -euo pipefail

# 8B is not in the default set (time/cost decision); to include it: SIZES="Qwen/Qwen3-1.7B Qwen/Qwen3-4B Qwen/Qwen3-8B"
SIZES="${SIZES:-Qwen/Qwen3-1.7B Qwen/Qwen3-4B}"
EPOCHS="${EPOCHS:-2}"
FP8="${FP8:-0}"
VARIANTS="${VARIANTS:-bf16}"
if [ "$FP8" = "1" ]; then case " $VARIANTS " in *" fp8w "*) ;; *) VARIANTS="$VARIANTS fp8w" ;; esac; fi
PORT=8000

wait_server() {  # $1 server pid, $2 log
  for i in $(seq 1 120); do
    if curl -s "http://localhost:${PORT}/v1/models" >/dev/null 2>&1; then return 0; fi
    if ! kill -0 "$1" 2>/dev/null; then
      echo "vLLM died on startup. Last lines of $2:" >&2; tail -n 30 "$2" >&2; return 1
    fi
    sleep 5
  done
  echo "vLLM did not start within 10 min" >&2; return 1
}

run_one() {  # $1 base model, $2 tag, $3 extra vllm args (e.g. --quantization fp8), $4 result name
  local base="$1" tag="$2" extra="$3" name="$4"
  echo "=== serve $base ($name) ==="
  BASE_MODEL="$base" EXTRA_ARGS="$extra" bash scripts/serve_vllm.sh "outputs/qlora-${tag}" > "outputs/vllm-${name}.log" 2>&1 &
  local pid=$!
  trap 'kill $pid 2>/dev/null || true' RETURN
  wait_server "$pid" "outputs/vllm-${name}.log"
  .venv/bin/python src/07_eval_harness.py --name "$name" --backend openai --model crm \
      --base-url "http://localhost:${PORT}/v1" --send-template-kwargs
  .venv/bin/python src/09_bench_vllm.py --base-url "http://localhost:${PORT}/v1" --model crm --name "$name"
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  sleep 10
}

mkdir -p outputs results
if [ "${GPU_MON:-1}" = "1" ] && command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu,clocks.sm \
    --format=csv -l 2 > outputs/gpu_monitor.csv 2>/dev/null &
  MON_PID=$!
  trap 'kill $MON_PID 2>/dev/null || true' EXIT
fi
for base in $SIZES; do
  tag="$(basename "$base" | tr 'A-Z' 'a-z')"
  # the folder is created early (checkpoints); only the final adapter proves training finished
  if [ -f "outputs/qlora-${tag}/adapter_model.safetensors" ]; then
    echo "=== training of $base already done (adapter_model.safetensors), skipping ==="
  else
    echo "=== training $base ==="
    .venv/bin/python src/06_qlora_sft.py --model "$base" --out "outputs/qlora-${tag}" --epochs "$EPOCHS" --no-push 2>&1 | tee "outputs/train-${tag}.log"
  fi
  for v in $VARIANTS; do
    case "$v" in
      bf16) vargs="" ;;
      fp8w) vargs="--quantization fp8" ;;
      kvfp8) vargs="--kv-cache-dtype fp8" ;;
      fp8w-kvfp8) vargs="--quantization fp8 --kv-cache-dtype fp8" ;;
      *) echo "variante desconhecida: $v (use bf16, fp8w, kvfp8, fp8w-kvfp8)" >&2; exit 2 ;;
    esac
    run_one "$base" "$tag" "$vargs" "${tag}-${v}"
  done
  .venv/bin/python tools/compare_variants.py --tag "$tag" || echo "compare_variants: veja o veredito acima"
done
echo "done. Results in results/ (metrics only). Run the gate: python src/08_gate.py --results results/<name>.json"
