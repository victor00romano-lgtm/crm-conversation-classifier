#!/usr/bin/env python
"""Load test against an OpenAI-compatible server (vLLM): TTFT, tokens/s and throughput per concurrency level.

1) start the server:  bash scripts/serve_vllm.sh
2) run:               python src/09_bench_vllm.py --model crm --levels 1,4,16,32 --n 64
The messages/s measured here feeds tools/cost_per_1k.py.
"""
import argparse
import asyncio
import json
import time
from pathlib import Path

from openai import AsyncOpenAI

from common import build_messages, load_config, read_jsonl


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))] if xs else None


async def one(client, args, cfg, text, extra):
    t0 = time.perf_counter()
    first, n_out, chunks = None, 0, 0
    stream = await client.chat.completions.create(
        model=args.model, messages=build_messages(cfg, text), temperature=0,
        max_tokens=args.max_tokens, stream=True,
        stream_options={"include_usage": True}, extra_body=extra)
    async for ch in stream:
        if ch.choices and ch.choices[0].delta.content:
            chunks += 1
            if first is None:
                first = time.perf_counter()
        if getattr(ch, "usage", None):
            n_out = ch.usage.completion_tokens
    t1 = time.perf_counter()
    n_out = n_out or chunks
    first = first or t1
    return {
        "ttft": first - t0,
        "total": t1 - t0,
        "tokens": n_out,
        "tpot": (t1 - first) / max(1, n_out - 1),
    }


async def run_level(client, args, cfg, texts, conc, extra):
    sem = asyncio.Semaphore(conc)

    async def guarded(t):
        async with sem:
            return await one(client, args, cfg, t, extra)

    t0 = time.perf_counter()
    res = await asyncio.gather(*[guarded(t) for t in texts])
    wall = time.perf_counter() - t0
    toks = sum(r["tokens"] for r in res)
    return {
        "concurrency": conc,
        "requests": len(res),
        "wall_s": round(wall, 2),
        "msgs_per_s": round(len(res) / wall, 3),
        "out_tokens_per_s": round(toks / wall, 1),
        "ttft_p50_s": round(pct([r["ttft"] for r in res], 50), 3),
        "ttft_p95_s": round(pct([r["ttft"] for r in res], 95), 3),
        "tpot_p50_ms": round(1000 * pct([r["tpot"] for r in res], 50), 1),
        "latency_p95_s": round(pct([r["total"] for r in res], 95), 3),
    }


async def main_async(args):
    cfg = load_config(args.config)
    d = Path(cfg["data"]["dir"])
    src = d / "gold_unlabeled.jsonl" if (d / "gold_unlabeled.jsonl").exists() else d / "train_unlabeled.jsonl"
    texts = [r["text"] for r in read_jsonl(src)]
    texts = (texts * (args.n // max(1, len(texts)) + 1))[: args.n]
    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=300)
    extra = {"chat_template_kwargs": {"enable_thinking": False}}

    print("aquecendo...")
    await run_level(client, args, cfg, texts[:5], 1, extra)
    rows = []
    for lvl in [int(x) for x in args.levels.split(",")]:
        r = await run_level(client, args, cfg, texts, lvl, extra)
        rows.append(r)
        print(r)
    Path("results").mkdir(exist_ok=True)
    out = Path("results") / f"bench_{args.name}.json"
    out.write_text(json.dumps({"model": args.model, "levels": rows}, indent=2))
    print("saved to", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="crm")
    ap.add_argument("--name", default="vllm")
    ap.add_argument("--levels", default="1,4,16,32")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=96)
    asyncio.run(main_async(ap.parse_args()))
