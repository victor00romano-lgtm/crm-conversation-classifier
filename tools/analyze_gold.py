#!/usr/bin/env python
"""Gold set statistics (150) and comparison with the teacher-labeled dataset.
No dependencies beyond the stdlib and src/common.py. Prints no conversation text, only ids and labels.
Usage: python tools/analyze_gold.py [--teacher data/gold_teacher.jsonl] [--out gold_report.md]
"""
import argparse, json, math, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import load_config, read_jsonl, macro_f1, accuracy, bootstrap_ci

ap = argparse.ArgumentParser()
ap.add_argument("--teacher", default="data/gold_teacher.jsonl")
ap.add_argument("--out", default="RELATORIO_GOLD.md")
a = ap.parse_args()
cfg = load_config("config.yaml"); d = Path(cfg["data"]["dir"]); F = cfg["task"]["fields"]
gate = cfg["gate"]; primary = cfg["task"].get("primary_field", "intencao")
gold = {r["id"]: r for r in read_jsonl(d / "gold.jsonl")}
train = read_jsonl(d / "train_labeled.jsonl")
ids = sorted(gold)
out = []
P = out.append

def dist(rows, f):
    c = Counter(r["labels"][f] for r in rows); n = sum(c.values())
    return c, n
def js(p, q):
    m = [(x + y) / 2 for x, y in zip(p, q)]
    kl = lambda u, v: sum(x * math.log2(x / y) for x, y in zip(u, v) if x > 0)
    return (kl(p, m) + kl(q, m)) / 2
def kappa(x, y, labels):
    n = len(x); po = sum(1 for s, t in zip(x, y) if s == t) / n
    cx, cy = Counter(x), Counter(y)
    pe = sum(cx[c] * cy[c] for c in labels) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")

P(f"# Gold report ({len(gold)} items) and comparison with the teacher dataset\n")
P(f"Gate set before the results: macro-F1 of `{primary}` >= {gate['min_macro_f1']} and valid JSON >= {gate['min_json_valid']}.\n")

P("## 1. Gold distribution per field (n, %) and support per class\n")
rows = list(gold.values())
for f, opts in F.items():
    c, n = dist(rows, f)
    P(f"**{f}**: " + ", ".join(f"{o} {c[o]} ({100*c[o]/n:.0f}%)" for o in opts))
    miss = [o for o in opts if c[o] == 0]; few = [o for o in opts if 0 < c[o] < 5]
    if miss: P(f"  - absent from gold: {', '.join(miss)}")
    if few: P(f"  - suporte < 5: {', '.join(f'{o}={c[o]}' for o in few)}")
P("")

P("## 2. Gold (human) vs training set labeled by the teacher (2000)\n")
P("Distribution difference per field (Jensen-Shannon divergence in bits; 0 = identical, 1 = disjoint). A difference in proportions may come from gold being human-labeled, from sampling (n=150) or from teacher bias; this number does not separate the causes.\n")
P("| field | JS (bits) | largest differences (gold% vs train%) |"); P("|---|---|---|")
for f, opts in F.items():
    cg, ng = dist(rows, f); ct, nt = dist(train, f)
    pg = [cg[o] / ng for o in opts]; pt = [ct[o] / nt for o in opts]
    diffs = sorted(zip(opts, pg, pt), key=lambda t: -abs(t[1] - t[2]))[:3]
    P(f"| {f} | {js(pg, pt):.3f} | " + "; ".join(f"{o} {100*x:.0f}% vs {100*y:.0f}%" for o, x, y in diffs) + " |")
P("")

# pilot: r1 vs r2 vs final gold (annotation consistency)
r1 = {r["id"]: r["labels"] for r in read_jsonl(d / "gold_pilot_r1.jsonl")}
r2 = {r["id"]: r["labels"] for r in read_jsonl(d / "gold_pilot_r2.jsonl")}
common_ids = sorted(set(r1) & set(r2) & set(gold))
P(f"## 3. Annotation consistency in the pilot ({len(common_ids)} items, round 1 vs round 2)\n")
P("Practical ceiling: a model hardly agrees with gold more than humans agree with each other.\n")
P("| field | agreement r1 x r2 | kappa r1 x r2 | final gold = r2? |"); P("|---|---|---|---|")
for f, opts in F.items():
    x = [r1[i][f] for i in common_ids]; y = [r2[i][f] for i in common_ids]
    g = [gold[i]["labels"][f] for i in common_ids]
    P(f"| {f} | {100*accuracy(x, y):.0f}% | {kappa(x, y, opts):.2f} | {100*accuracy(g, y):.0f}% |")
P("")

tp = Path(a.teacher)
if tp.exists():
    T = {r["id"]: r for r in read_jsonl(tp)}
    ci = [i for i in ids if i in T]
    P(f"## 4. Teacher vs gold ({len(ci)}/{len(ids)} items with valid output)\n")
    P("| field | accuracy | macro-F1 (95% CI) | kappa |"); P("|---|---|---|---|")
    disc = {}
    for f, opts in F.items():
        yt = [gold[i]["labels"][f] for i in ci]; yp = [T[i]["labels"][f] for i in ci]
        lo, hi = bootstrap_ci(yt, yp, lambda t, p: macro_f1(t, p, opts))
        P(f"| {f} | {100*accuracy(yt, yp):.0f}% | {macro_f1(yt, yp, opts):.3f} ({lo:.3f}-{hi:.3f}) | {kappa(yt, yp, opts):.2f} |")
        disc[f] = [(i, gold[i]["labels"][f], T[i]["labels"][f]) for i in ci if gold[i]["labels"][f] != T[i]["labels"][f]]
    P("")
    P("## 5. Disagreements (not necessarily 'errors': gold has a single annotator)\n")
    for f in F:
        c = Counter((g, t) for _, g, t in disc[f])
        P(f"**{f}**: {len(disc[f])} disagreements. Most common pairs (gold -> teacher): " + ", ".join(f"{g}->{t} x{n}" for (g, t), n in c.most_common(5)))
    P("")
    Path("results").mkdir(exist_ok=True)
    json.dump({f: [{"id": i, "gold": g, "teacher": t} for i, g, t in v] for f, v in disc.items()},
              open("results/discordancias_gold_teacher.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
else:
    P(f"## 4. Teacher vs gold\n\nNo `{a.teacher}` yet. Run the teacher on gold and run this script again.\n")

Path(a.out).write_text("\n".join(out), encoding="utf-8")
print("\n".join(out))
