#!/usr/bin/env bash
# Monitoring and Nsight Systems on the L4, without Triton. NOT fully tested: run and read each step.
#   bash scripts/profile_gpu.sh monitor [out.csv]     # nvidia-smi every 1 s (Ctrl-C to stop)
#   bash scripts/profile_gpu.sh train                  # nsys on the SFT smoke run (06 --smoke); MODEL=Qwen/Qwen3-1.7B
#   bash scripts/profile_gpu.sh serve <adapter> <tag>  # starts vLLM under nsys, records only during the bench, stops
# Outputs in outputs/ (nsys_*.nsys-rep opens in Nsight Systems; *_stats.txt is text). No CRM data: kernel times only.
# What to look at: % of time the GPU is busy vs idle (gaps between kernels), top kernels by time (cuda_gpu_kern_sum),
# host<->device copies (cuda_gpu_mem_time_sum) and, in vLLM, whether decode is memory bound.
# Look for nsys in /usr/local/cuda/bin or install: sudo apt install nsight-systems-cli (package name varies).
set -euo pipefail
NSYS="${NSYS:-$(command -v nsys || echo /usr/local/cuda/bin/nsys)}"
cmd="${1:-}"; shift || true
mkdir -p outputs

need_nsys() { [ -x "$NSYS" ] || { echo "nsys not found ($NSYS). Set NSYS=/path/nsys or install the Nsight Systems CLI." >&2; exit 1; }; }

case "$cmd" in
  monitor)
    out="${1:-outputs/gpu_monitor.csv}"
    exec nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu,clocks.sm \
      --format=csv -l 1 > "$out"
    ;;
  train)
    need_nsys
    MODEL="${MODEL:-Qwen/Qwen3-1.7B}"
    "$NSYS" profile -o outputs/nsys_train --force-overwrite true --trace=cuda,nvtx,osrt,cublas,cudnn \
      .venv/bin/python src/06_qlora_sft.py --smoke --model "$MODEL" --out outputs/qlora-nsys-smoke --no-push
    "$NSYS" stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum outputs/nsys_train.nsys-rep \
      > outputs/nsys_train_stats.txt 2>&1 || true
    echo "done: outputs/nsys_train.nsys-rep and outputs/nsys_train_stats.txt"
    ;;
  serve)
    need_nsys
    ADAPTER="${1:?uso: serve <adapter> <tag>}"; TAG="${2:?uso: serve <adapter> <tag>}"
    SESSION="vllm$$"
    "$NSYS" launch --session-new="$SESSION" --trace=cuda,nvtx,osrt \
      env BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-4B}" EXTRA_ARGS="${EXTRA_ARGS:-}" bash scripts/serve_vllm.sh "$ADAPTER" \
      > "outputs/vllm-nsys-${TAG}.log" 2>&1 &
    pid=$!
    trap 'kill $pid 2>/dev/null || true; "$NSYS" shutdown --session="$SESSION" 2>/dev/null || true' EXIT
    for i in $(seq 1 120); do curl -s http://localhost:8000/v1/models >/dev/null 2>&1 && break; sleep 5; done
    "$NSYS" start --session="$SESSION" -o "outputs/nsys_serve_${TAG}" --force-overwrite=true
    .venv/bin/python src/09_bench_vllm.py --model crm --name "nsys-${TAG}" --levels 1,16 --n 32
    "$NSYS" stop --session="$SESSION"
    "$NSYS" stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum "outputs/nsys_serve_${TAG}.nsys-rep" \
      > "outputs/nsys_serve_${TAG}_stats.txt" 2>&1 || true
    echo "done: outputs/nsys_serve_${TAG}.nsys-rep (benchmarking under nsys is slower: do not use these times as cost)"
    ;;
  *) sed -n 2,9p "$0"; exit 2 ;;
esac
