#!/usr/bin/env python
"""Anonymizes messages (CSV or JSONL) before any use by a model or API.

Regex does NOT catch everything: proper names and addresses get through. Use --names-file with known
names (customers, attendants) and REVIEW the samples in the report by hand.

Usage:
  python src/01_anonymize.py --input raw.csv --text-col mensagem --conv-col conversa \
      --out data/anon.jsonl [--names-file names.txt]
"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

from anonymizer import scrub_regex

def load_salt(data_dir):
    env = os.environ.get("ANON_SALT")
    if env:
        return env
    p = Path(data_dir) / ".salt"
    if p.exists():
        return p.read_text().strip()
    p.parent.mkdir(parents=True, exist_ok=True)
    salt = hashlib.sha256(os.urandom(32)).hexdigest()
    p.write_text(salt)
    print(f"[info] new salt saved to {p} (do not commit it)")
    return salt


def h(salt, value):
    return hashlib.sha256((salt + str(value)).encode()).hexdigest()[:12]


def read_rows(path):
    p = Path(path)
    if p.suffix.lower() == ".jsonl":
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
    else:
        with open(p, encoding="utf-8-sig", newline="") as f:
            sample = f.read(4096)
            f.seek(0)
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            except csv.Error:
                dialect = csv.excel
            yield from csv.DictReader(f, dialect=dialect)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", default="data/anon.jsonl")
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--conv-col", default="conversation_id")
    ap.add_argument("--names-file")
    ap.add_argument("--min-chars", type=int, default=3)
    ap.add_argument("--n-samples", type=int, default=40)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    salt = load_salt(out.parent)
    names = [n.strip() for n in Path(args.names_file).read_text(encoding='utf-8').splitlines() if n.strip()] if args.names_file else []
    counts = Counter()
    kept, dropped = [], 0

    def clean(t):
        t, _ = scrub_regex(t, counts, names=names)
        return t

    for i, row in enumerate(read_rows(args.input)):
        text = (row.get(args.text_col) or "").strip()
        if len(text) < args.min_chars:
            dropped += 1
            continue
        conv = row.get(args.conv_col, f"row{i}")
        kept.append(
            {
                "id": h(salt, f"{conv}|{i}"),
                "conversation_id": h(salt, conv),
                "text": clean(text),
            }
        )

    with open(out, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    rng = random.Random(0)
    samples = rng.sample(kept, min(args.n_samples, len(kept)))
    report = {
        "rows_in": len(kept) + dropped,
        "rows_out": len(kept),
        "dropped_short": dropped,
        "replacements": dict(counts),
        "review_samples": [s["text"] for s in samples],
    }
    rp = out.with_suffix(".report.json")
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"ok: {len(kept)} lines in {out}")
    print("substituicoes:", dict(counts))
    print(f"REVIEW the samples in {rp} by hand (names, addresses and indirect data escape the regex).")


if __name__ == "__main__":
    sys.exit(main())
