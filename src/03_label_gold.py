#!/usr/bin/env python
"""Terminal labeling tool for the gold set. Saves after each item and resumes where it stopped.

Keys: option number (or the exact text) | s = skip | b = back | q = quit
Usage: python src/03_label_gold.py                         (full gold -> data/gold.jsonl)
     python src/03_label_gold.py --limit 30 --dst gold_pilot_r1.jsonl   (pilot, annotator 1)
     python src/03_label_gold.py --limit 30 --dst gold_pilot_r2.jsonl   (same 30, annotator 2, without seeing the first)
     python src/03_label_gold.py --hard 10 --dst gold_pilot_b_r1.jsonl (hard items only: window 2+ or excerpt with [...])
"""
import argparse
import os
from pathlib import Path

from common import load_config, read_jsonl, write_jsonl


def save(path, items, labeled):
    rows = [
        {"id": it["id"], "text": it["text"], "labels": labeled[it["id"]]}
        for it in items
        if it["id"] in labeled
    ]
    tmp = str(path) + ".tmp"
    write_jsonl(tmp, rows)
    os.replace(tmp, path)


def ask_field(name, options):
    print(f"  {name}:")
    for i, o in enumerate(options, 1):
        print(f"    {i}) {o}")
    while True:
        a = input(f"  {name}> ").strip().lower()
        if a in ("s", "b", "q"):
            return a
        if a.isdigit() and 1 <= int(a) <= len(options):
            return options[int(a) - 1]
        if a in options:
            return a
        print("  invalid input")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--limit", type=int, default=0, help="uses only the first N gold items (pilot)")
    ap.add_argument("--hard", type=int, default=0, help="uses only N hard items (window>1 or excerpt shortened with [...]), ignoring --limit")
    ap.add_argument("--dst", default="gold.jsonl", help="output file inside data/")
    args = ap.parse_args()
    cfg = load_config(args.config)
    d = Path(cfg["data"]["dir"])
    src, dst = d / "gold_unlabeled.jsonl", d / args.dst
    items = read_jsonl(src)
    if args.hard:
        items = [it for it in items if it.get("n_parts", 1) > 1 or "[...]" in it["text"]][: args.hard]
    elif args.limit:
        items = items[: args.limit]
    labeled = {r["id"]: r["labels"] for r in read_jsonl(dst)} if dst.exists() else {}
    fields = cfg["task"]["fields"]

    i = next((k for k, it in enumerate(items) if it["id"] not in labeled), len(items))
    while i < len(items):
        it = items[i]
        if it["id"] in labeled:
            i += 1
            continue
        print("\n" + "=" * 70)
        parte = f"  | TRECHO {it['part']}/{it['n_parts']}" + (" (starts in the middle of the conversation)" if it.get("part", 1) > 1 else "") if it.get("n_parts", 1) > 1 else ""
        print(f"[{len(labeled)}/{len(items)} labeled]  item {i + 1}{parte}")
        print(it["text"])
        print("-" * 70)
        labels, action = {}, None
        for name, options in fields.items():
            a = ask_field(name, options)
            if a in ("s", "b", "q"):
                action = a
                break
            labels[name] = a
        if action == "q":
            break
        if action == "s":
            i += 1
            continue
        if action == "b":
            i = max(0, i - 1)
            labeled.pop(items[i]["id"], None)
            save(dst, items, labeled)
            continue
        labeled[it["id"]] = labels
        save(dst, items, labeled)
        i += 1

    save(dst, items, labeled)
    print(f"\nsaved: {len(labeled)}/{len(items)} in {dst}")


if __name__ == "__main__":
    main()
