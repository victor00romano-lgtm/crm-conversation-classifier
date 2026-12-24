#!/usr/bin/env python
"""Splits by CONVERSATION (no leakage): gold (for you to label) and train (for the teacher to label).

Assignments are saved in data/splits_manifest.json. Running again (e.g. raising n_gold from 150
to 300) only EXTENDS: conversations already assigned to gold or train never change sides.
If data runs out, the script warns instead of mixing.

Usage: python src/02_make_splits.py --input data/anon.jsonl
Outputs: data/gold_unlabeled.jsonl, data/train_unlabeled.jsonl, data/splits_manifest.json, data/splits_report.json
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from common import load_config, read_jsonl, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/anon.jsonl")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--min-chars", type=int, default=10)
    ap.add_argument("--train-per-conv", type=int, default=2)
    args = ap.parse_args()

    cfg = load_config(args.config)
    d = cfg["data"]
    seed = d["seed"]
    out = Path(d["dir"])
    rows = [r for r in read_jsonl(args.input) if len(r["text"]) >= args.min_chars]

    by_conv = defaultdict(list)
    for r in rows:
        by_conv[r["conversation_id"]].append(r)
    convs = sorted(by_conv)  # canonical order, then shuffled with a fixed seed
    random.Random(seed).shuffle(convs)

    mpath = out / "splits_manifest.json"
    man = json.loads(mpath.read_text()) if mpath.exists() else {"gold_convs": [], "train_convs": []}
    gold_c = [c for c in man["gold_convs"] if c in by_conv]
    train_c = [c for c in man["train_convs"] if c in by_conv]
    assigned = set(gold_c) | set(train_c)
    free = [c for c in convs if c not in assigned]

    def pick_train(conv):
        rng = random.Random(f"{seed}|train|{conv}")
        msgs = sorted(by_conv[conv], key=lambda r: r["id"])
        return rng.sample(msgs, min(args.train_per_conv, len(msgs)))

    def pick_gold(conv):
        rng = random.Random(f"{seed}|gold|{conv}")
        return rng.choice(sorted(by_conv[conv], key=lambda r: r["id"]))

    # gold grows from the start of the free list; train from the end
    while len(gold_c) < d["n_gold"] and free:
        gold_c.append(free.pop(0))
    n_train_now = sum(len(pick_train(c)) for c in train_c)
    while n_train_now < d["n_train"] and free:
        c = free.pop()
        train_c.append(c)
        n_train_now += len(pick_train(c))

    gold = [pick_gold(c) for c in gold_c]
    train = [m for c in train_c for m in pick_train(c)][: d["n_train"]]

    overlap = len(set(gold_c) & set(train_c))
    assert overlap == 0, "leakage: conversation in both gold and train"

    write_jsonl(out / "gold_unlabeled.jsonl", gold)
    write_jsonl(out / "train_unlabeled.jsonl", train)
    mpath.write_text(json.dumps({"gold_convs": gold_c, "train_convs": train_c}))

    def avg_len(xs):
        return round(sum(len(x["text"]) for x in xs) / max(1, len(xs)), 1)

    report = {
        "chunks_total": len(rows),
        "conversations_total": len(convs),
        "gold": len(gold),
        "train": len(train),
        "conversations_used": {"gold": len(gold_c), "train": len(train_c)},
        "conversations_unassigned": len(free),
        "avg_chars": {"gold": avg_len(gold), "train": avg_len(train)},
        "overlap_conversations": overlap,
    }
    (out / "splits_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if len(gold) < d["n_gold"] or len(train) < d["n_train"]:
        print("[warning] not enough data for the requested sizes; fetch more conversations or lower n_gold/n_train.")


if __name__ == "__main__":
    main()
