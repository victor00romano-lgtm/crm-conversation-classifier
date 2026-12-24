#!/usr/bin/env bash
# Round 2 on the L4, from the project root:  bash scripts/round2.sh  (installs, downloads the 4B, smoke run, trains and evaluates)
# Continues the Qwen3-4B LoRA adapter (--init-adapter). 3 seeds with the 100 human items and 3 control seeds.
set -euo pipefail
BASE="Qwen/Qwen3-4B"
ADAPTER="adapters/qlora-qwen3-4b"
SEEDS="${SEEDS:-1 2 3}"
LR="${LR:-5e-5}"

# shuts the machine down when done, with or without errors (5 min to cancel: sudo shutdown -c). To keep it on: SHUTDOWN=0
desliga() {
  rc=$?
  if [ "${SHUTDOWN:-1}" = "1" ] && [ "${MODO:-}" != "smoke" ]; then
    echo "End (code $rc). Shutting down in 5 minutes; to cancel: sudo shutdown -c"
    sudo shutdown -h +5 || echo "Could NOT shut down: stop the instance from the console."
  fi
}
MODO="${1:-}"
trap desliga EXIT

command -v nvidia-smi >/dev/null || { echo "No nvidia-smi: this machine has no GPU/driver."; exit 1; }
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
if [ ! -f .venv/ready ]; then
  python3 -m venv .venv || { sudo apt-get update && sudo apt-get install -y python3-venv && python3 -m venv .venv; }
  .venv/bin/pip install -U pip
  .venv/bin/pip install torch==2.15.0 transformers==5.27.1 peft==0.22.0 trl==1.20.0 bitsandbytes==0.51.0 accelerate datasets pyyaml numpy
  touch .venv/ready
fi
PY=.venv/bin/python
mkdir -p outputs results
$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 'torch cannot see the GPU')"

echo "=== baixando o Qwen3-4B ==="
$PY -c "from huggingface_hub import snapshot_download; snapshot_download('$BASE')"
$PY tools/build_round2.py

echo "=== smoke (10 passos) ==="
rm -rf outputs/round2-smoke
$PY src/06_qlora_sft.py --model "$BASE" --init-adapter "$ADAPTER" --train data/round2/train_mix.jsonl \
    --out outputs/round2-smoke --lr "$LR" --no-4bit --smoke --no-push 2>&1 | tee outputs/round2-smoke.log
if grep -qiE "loss[^0-9a-z]+(nan|inf)" outputs/round2-smoke/train_log.jsonl; then echo "smoke run with NaN/inf loss: stopping."; exit 1; fi
echo "smoke OK"
if [ "${1:-}" = "smoke" ]; then exit 0; fi

evaluate() {  # $1 name, $2 adapter
  $PY src/07_eval_harness.py --name "$1-final" --backend hf --model "$BASE" --adapter "$2" --gold data/gold_final_150.jsonl
  $PY src/07_eval_harness.py --name "$1-v1" --backend hf --model "$BASE" --adapter "$2" --gold data/gold.jsonl
}

# reference: the current adapter, evaluated the SAME way (the old 0.589 was measured on vLLM)
evaluate round2-antes "$ADAPTER"

for s in $SEEDS; do
  for tipo in mix controle; do
    out="outputs/round2-${tipo}-s${s}"
    if [ ! -f "$out/adapter_model.safetensors" ]; then
      $PY src/06_qlora_sft.py --model "$BASE" --init-adapter "$ADAPTER" --train "data/round2/train_${tipo}.jsonl" \
          --out "$out" --lr "$LR" --epochs 2 --seed "$s" --no-4bit --no-push 2>&1 | tee "$out.log"
    fi
    evaluate "round2-${tipo}-s${s}" "$out"
  done
done

$PY tools/summarize_round2.py results/round2-*_preds.jsonl | tee results/round2_resumo.txt
tar czf round2_results.tgz results/round2* outputs/round2-*
echo "Done: results in round2_results.tgz."
