#!/usr/bin/env python
"""Cost per thousand messages: own model (GPU-hour) vs reference API (price per token).
Prices are arguments (they change over time): check the official pages before using them.

Example:
  python tools/cost_per_1k.py --gpu-hour-usd 1.0 --msgs-per-sec 6.5 --util 0.6 \
      --avg-in-tokens 450 --avg-out-tokens 40 --api-in-per-m 0.5 --api-out-per-m 2.0
"""
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-hour-usd", type=float, required=True)
    ap.add_argument("--msgs-per-sec", type=float, required=True, help="measured by src/09_bench_vllm.py")
    ap.add_argument("--util", type=float, default=1.0, help="fraction of time the GPU is busy (0-1)")
    ap.add_argument("--avg-in-tokens", type=float, required=True)
    ap.add_argument("--avg-out-tokens", type=float, required=True)
    ap.add_argument("--api-in-per-m", type=float, required=True, help="USD per 1M input tokens")
    ap.add_argument("--api-out-per-m", type=float, required=True, help="USD per 1M output tokens")
    args = ap.parse_args()

    own_1k = args.gpu_hour_usd / (args.msgs_per_sec * 3600 * args.util) * 1000
    api_1k = (args.avg_in_tokens * args.api_in_per_m + args.avg_out_tokens * args.api_out_per_m) / 1e6 * 1000
    print(f"Own model     : US$ {own_1k:.4f} per 1000 messages (GPU {args.util:.0%} busy)")
    print(f"Reference API : US$ {api_1k:.4f} per 1000 messages")
    if own_1k > 0:
        print(f"Razao API/proprio: {api_1k / own_1k:.2f}x")
    # minimum utilization at which the own model breaks even with the API
    be = args.gpu_hour_usd / (args.msgs_per_sec * 3600) * 1000 / api_1k if api_1k else float("inf")
    print(f"Break-even: the own model pays off if the GPU is busy more than {be:.0%} of the time"
          if be <= 1 else "With these numbers the own model does not break even even at 100% utilization.")


if __name__ == "__main__":
    main()
