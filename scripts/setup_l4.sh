#!/usr/bin/env bash
# Setup on a g6.2xlarge instance (L4, 8 vCPUs) with the Deep Learning AMI (PyTorch). Run from the project root.
set -euo pipefail

python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements-gpu.txt

# Optional on the L4 (Ada): flash-attn 2 (slow to build). Then use --flash in 06_qlora_sft.py
# pip install flash-attn --no-build-isolation

# vLLM in a separate venv (avoids version conflicts with trl/transformers)
python3 -m venv .venv-vllm
.venv-vllm/bin/pip install -U pip vllm

echo
echo "Proximos passos:"
echo "  1) huggingface-cli login   (only to push the adapter to the Hub; not needed to download Qwen)"
echo "  2) tmux new -s train       (run training inside tmux)"
echo "  3) nvidia-smi              (confirme a L4)"
echo "  4) python src/06_qlora_sft.py --smoke   (checks the pipeline with 10 examples)"
echo "REMEMBER: stop the instance after each long block."
