#!/usr/bin/env python
"""Evaluation on the gold set with two backends, same metric and same prompt:
  --backend hf      local model (optional LoRA adapter, optional 4-bit)
  --backend openai  any compatible endpoint (vLLM server, teacher API, reference model)

Examples:
  python src/07_eval_harness.py --name qwen_qlora --backend hf --model Qwen/Qwen3-8B --adapter outputs/qlora-run1 --latest
  python src/07_eval_harness.py --name base_bf16 --backend hf --model Qwen/Qwen3-8B
  python src/07_eval_harness.py --name teacher --backend openai --base-url URL --model NAME --api-key-env TEACHER_API_KEY
  python src/07_eval_harness.py --name vllm --backend openai --base-url http://localhost:8000/v1 --model crm --send-template-kwargs
"""
import argparse
import asyncio
import json
import os
import statistics
import time
from pathlib import Path

from common import (build_messages, load_config, read_jsonl, render_prompt, score_predictions,
                    write_jsonl)


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))] if xs else None


def gen_hf(args, cfg, rows):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    on_gpu = torch.cuda.is_available()
    # on CPU use float32 (bf16 on CPU is slow and varies between processors)
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if on_gpu else torch.float32
    if getattr(args, 'dtype', 'auto') != 'auto':
        dtype = getattr(torch, args.dtype)
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {}
    if args.load_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    if on_gpu:
        kw["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, **kw)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    prompts = [render_prompt(tok, cfg, r["text"]) for r in rows]
    outs, lat = [], []
    for i in range(0, len(prompts), args.batch):
        enc = tok(prompts[i : i + args.batch], return_tensors="pt", padding=True).to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                               pad_token_id=tok.pad_token_id)
        dt = time.perf_counter() - t0
        new = g[:, enc["input_ids"].shape[1]:]
        outs += tok.batch_decode(new, skip_special_tokens=True)
        lat += [dt] * new.shape[0]  # batch latency assigned to each item
        print(f"{min(i + args.batch, len(prompts))}/{len(prompts)}", end="\r")
    return outs, lat, {}


async def gen_openai_async(args, cfg, rows):
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=args.base_url, api_key=os.environ.get(args.api_key_env, "EMPTY"))
    sem = asyncio.Semaphore(args.concurrency)
    usage = {"in": 0, "out": 0}
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if args.send_template_kwargs else None

    async def one(r):
        async with sem:
            t0 = time.perf_counter()
            for attempt in range(3):
                try:
                    resp = await client.chat.completions.create(
                        model=args.model, messages=build_messages(cfg, r["text"]),
                        temperature=0, max_tokens=args.max_new_tokens, extra_body=extra)
                    if resp.usage:
                        usage["in"] += resp.usage.prompt_tokens
                        usage["out"] += resp.usage.completion_tokens
                    return resp.choices[0].message.content, time.perf_counter() - t0
                except Exception as e:
                    last = e
                    await asyncio.sleep(2 ** attempt)
            print("[failed]", last)
            return "", time.perf_counter() - t0

    res = await asyncio.gather(*[one(r) for r in rows])
    return [x[0] for x in res], [x[1] for x in res], usage


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--gold", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--backend", choices=["hf", "openai"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--base-url")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--send-template-kwargs", action="store_true",
                    help="sends enable_thinking=False (use with vLLM/Qwen3; third-party APIs may reject it)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto",
                    help="hf backend: model precision (auto = bf16 on a supporting GPU, fp32 on CPU)")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--latest", action="store_true", help="copies metrics to results/latest_eval.json (used by CI)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    gold = read_jsonl(args.gold or Path(cfg["data"]["dir"]) / "gold.jsonl")
    print(f"gold: {len(gold)} examples | backend={args.backend} | model={args.model} adapter={args.adapter}")

    t0 = time.perf_counter()
    if args.backend == "hf":
        outs, lat, usage = gen_hf(args, cfg, gold)
    else:
        outs, lat, usage = asyncio.run(gen_openai_async(args, cfg, gold))
    wall = time.perf_counter() - t0

    metrics = score_predictions(gold, outs, cfg, n_boot=args.n_boot)
    result = {
        "name": args.name,
        "backend": args.backend,
        "model": args.model,
        "adapter": args.adapter,
        "metrics": metrics,
        "latency_s": {"p50": pct(lat, 50), "p95": pct(lat, 95), "mean": statistics.mean(lat) if lat else None},
        "wall_s": wall,
        "usage_tokens": usage,
    }
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"{args.name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    write_jsonl(out_dir / f"{args.name}_preds.jsonl",
                [{"id": g["id"], "gold": g["labels"], "raw": o} for g, o in zip(gold, outs)])
    if args.latest:
        (out_dir / "latest_eval.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))

    p = metrics["primary"]
    lo, hi = p["macro_f1_ci95"]
    print(f"\n[{args.name}] field '{p['field']}': macro-F1={p['macro_f1']:.3f} (95% CI {lo:.3f}-{hi:.3f})  "
          f"acc={p['accuracy']:.3f}  json_valid={metrics['json_valid']:.3f}  exact={metrics['exact_match']:.3f}")
    print(f"latency p50={result['latency_s']['p50']:.2f}s p95={result['latency_s']['p95']:.2f}s")


if __name__ == "__main__":
    main()
