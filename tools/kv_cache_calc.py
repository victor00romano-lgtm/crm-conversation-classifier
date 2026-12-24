#!/usr/bin/env python
"""KV cache size and how many sequences fit on the GPU.

  python tools/kv_cache_calc.py --config-json path/config.json --seq-len 4096 --batch 16
  python tools/kv_cache_calc.py --model Qwen/Qwen3-8B --gpu-gb 24 --weights-gb 16.4 --seq-len 2048
Check the values in the model's config.json (layers, KV heads, head_dim): do not rely on memory.
Then compare with torch.cuda.max_memory_allocated() on a real generation.
"""
import argparse
import json


def load_cfg(args):
    if args.config_json:
        return json.load(open(args.config_json, encoding="utf-8"))
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(args.model).to_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-json")
    ap.add_argument("--model")
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--kv-bytes", type=float, default=2, help="2=fp16/bf16, 1=fp8/int8, 0.5=int4")
    ap.add_argument("--gpu-gb", type=float)
    ap.add_argument("--weights-gb", type=float)
    ap.add_argument("--util", type=float, default=0.90)
    ap.add_argument("--overhead-gb", type=float, default=1.5, help="activations, CUDA context, fragmentation")
    args = ap.parse_args()
    if not (args.config_json or args.model):
        ap.error("provide --config-json or --model")

    c = load_cfg(args)
    layers = c["num_hidden_layers"]
    n_heads = c["num_attention_heads"]
    kv_heads = c.get("num_key_value_heads", n_heads)
    head_dim = c.get("head_dim") or c["hidden_size"] // n_heads

    per_token = 2 * layers * kv_heads * head_dim * args.kv_bytes  # 2 = K and V
    per_seq = per_token * args.seq_len
    print(f"camadas={layers}  cabecas_q={n_heads}  cabecas_kv={kv_heads}  head_dim={head_dim}")
    print(f"KV per token : {per_token / 1024:.1f} KiB")
    print(f"KV per seq   : {per_seq / 2**30:.2f} GiB  (seq_len={args.seq_len})")
    print(f"KV batch={args.batch}: {args.batch * per_seq / 2**30:.2f} GiB")
    if kv_heads < n_heads:
        print(f"GQA: {n_heads} query heads share {kv_heads} KV heads (MHA would use {n_heads // kv_heads}x more KV)")
    if args.gpu_gb and args.weights_gb:
        free = args.gpu_gb * args.util - args.weights_gb - args.overhead_gb
        if free <= 0:
            print("No memory left for KV: shrink the weights (quantize) or use another GPU.")
        else:
            print(f"KV budget: {free:.1f} GiB -> ~{int(free * 2**30 // per_seq)} sequences of {args.seq_len} tokens")


if __name__ == "__main__":
    main()
