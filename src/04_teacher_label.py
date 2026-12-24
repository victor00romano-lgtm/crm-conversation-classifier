#!/usr/bin/env python
"""Labels the 2k training examples with a teacher (any OpenAI-compatible API).

Send ONLY anonymized text and check the provider's terms before training on its outputs.
Resumes where it stopped. Records tokens used (for the cost calculation).

Usage (the key stays in an environment variable only, never in a chat or a file):
  PowerShell:  $env:TEACHER_API_KEY = "..."
  test of 20:  python src/04_teacher_label.py --base-url URL --model NAME --limit 20 --dst teacher_trial.jsonl
  train (2k):  python src/04_teacher_label.py --base-url URL --model NAME
  gold (to validate the teacher against YOUR labels):
                python src/04_teacher_label.py --base-url URL --model NAME --src gold_unlabeled.jsonl --dst gold_teacher.jsonl
"Thinking" mode is off by default (it spends tokens and ignores temperature). Use --thinking to turn it on.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path

from openai import AsyncOpenAI

from common import (build_messages, clean_pred, is_fully_valid, load_config, read_jsonl,
                    strict_parse)


def load_rubric(path):
    """Field definitions file WITHOUT the examples and pilot sections: the teacher gets the rubric,
    never AI-suggested labels. The student still sees the short config prompt (student prompt != teacher prompt)."""
    keep, on = [], True
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            on = not line[3:].lower().startswith(("exemplos", "piloto"))
        if on and not line.startswith("Exemplos abaixo"):
            keep.append(line)
    return "\n".join(keep).strip()


def messages_for(cfg, text, rubric):
    msgs = build_messages(cfg, text)
    if rubric:
        msgs[0]["content"] += "\n\nDefinicoes dos campos (siga-as):\n" + rubric
    return msgs


async def label_one(client, model, cfg, row, sem, usage, thinking=False, rubric=None):
    async with sem:
        for attempt in range(4):
            try:
                extra = {} if thinking else {"extra_body": {"thinking": {"type": "disabled"}}}
                r = await client.chat.completions.create(
                    model=model,
                    messages=messages_for(cfg, row["text"], rubric),
                    temperature=0,
                    max_tokens=2000 if thinking else 120,
                    **extra,
                )
                if r.usage:
                    usage["in"] += r.usage.prompt_tokens
                    usage["out"] += r.usage.completion_tokens
                pred = clean_pred(strict_parse(r.choices[0].message.content), cfg)
                return {"id": row["id"], "text": row["text"], "labels": pred if is_fully_valid(pred) else None}
            except Exception as e:  # rate limit, network, etc.
                await asyncio.sleep(2 ** attempt)
                last = e
        print(f"[failed] {row['id']}: {last}")
        return {"id": row["id"], "text": row["text"], "labels": None}


async def main_async(args):
    cfg = load_config(args.config)
    d = Path(cfg["data"]["dir"])
    src = d / args.src
    dst = d / args.dst
    rows = read_jsonl(src)
    if args.limit:
        rows = rows[: args.limit]
    done = {r["id"] for r in read_jsonl(dst)} if dst.exists() else set()
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(done)} already done, {len(todo)} to do")

    rubric = load_rubric(args.rubric) if args.rubric else None
    if rubric:
        print(f"rubric loaded from {args.rubric} ({len(rubric)} characters, without examples)")
    client = AsyncOpenAI(base_url=args.base_url or os.environ.get("TEACHER_BASE_URL"),
                         api_key=os.environ["TEACHER_API_KEY"])
    sem = asyncio.Semaphore(args.concurrency)
    usage = {"in": 0, "out": 0}
    invalid = 0
    with open(dst, "a", encoding="utf-8") as f:
        for coro in asyncio.as_completed([label_one(client, args.model, cfg, r, sem, usage, args.thinking, rubric) for r in todo]):
            res = await coro
            if res["labels"] is None:
                invalid += 1
                continue  # invalid ones are not saved; running again retries them
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
            f.flush()
    up = d / "teacher_usage.json"
    prev = json.loads(up.read_text()) if up.exists() else {"in": 0, "out": 0}
    up.write_text(json.dumps({"in": prev["in"] + usage["in"], "out": prev["out"] + usage["out"]}))
    print(f"invalid/failed: {invalid}  tokens: {usage}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--base-url")
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--rubric", help="e.g. a definitions file; goes into the TEACHER prompt (without the examples/pilot sections)")
    ap.add_argument("--src", default="train_unlabeled.jsonl")
    ap.add_argument("--dst", default="train_labeled.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="first N only (test)")
    ap.add_argument("--thinking", action="store_true", help="turns thinking mode on (more expensive; temperature is ignored)")
    asyncio.run(main_async(ap.parse_args()))
