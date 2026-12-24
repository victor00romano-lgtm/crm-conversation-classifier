"""Agreement between two labeling passes (or between a human and the teacher): % agreement and Cohen's kappa per field.

  python tools/kappa.py data/gold_pilot_r1.jsonl data/gold_pilot_r2.jsonl

Shows only counts and the label pairs that differed (never the text), to help refine the rubric.
"""
import json
import sys
from collections import Counter


def load(p):
    return {r["id"]: r["labels"] for r in (json.loads(l) for l in open(p, encoding="utf-8") if l.strip())}


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


r1, r2 = load(sys.argv[1]), load(sys.argv[2])
ids = [i for i in r1 if i in r2]
print(f"items in both passes: {len(ids)}")
for f in r1[ids[0]]:
    a, b = [r1[i][f] for i in ids], [r2[i][f] for i in ids]
    div = Counter((x, y) for x, y in zip(a, b) if x != y)
    print(f"\n{f}: acordo {sum(x == y for x, y in zip(a, b)) / len(ids):.0%}  kappa {kappa(a, b):.2f}")
    for (x, y), c in div.most_common(5):
        print(f"   {c}x  r1={x} / r2={y}")
