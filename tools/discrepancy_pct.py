#!/usr/bin/env python
"""Full table of % differences per field and class: gold (human, n=150) vs training set labeled by the teacher (n=2000).
Marks '*' when the training % falls outside the Wilson 95% CI of the gold % (difference larger than gold sampling noise).
Usage: python tools/discrepancy_pct.py [--out discrepancy_report.md]"""
import argparse, math, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from common import load_config, read_jsonl
ap = argparse.ArgumentParser(); ap.add_argument("--out", default="RELATORIO_DISCREPANCIAS.md"); a = ap.parse_args()
cfg = load_config("config.yaml"); d = Path(cfg["data"]["dir"]); F = cfg["task"]["fields"]
gold = read_jsonl(d / "gold.jsonl"); tr = read_jsonl(d / "train_labeled.jsonl")
def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h
out = [f"# % differences per class: gold (n={len(gold)}) vs teacher-labeled train (n={len(tr)})\n",
       "`diff` = gold - train, in percentage points. `*` = the training % falls outside the Wilson 95% CI of the gold %, i.e. the difference is larger than gold sampling noise. "
       "With n=150, rare classes have huge intervals; `*` does not say whether the cause is teacher bias, different sampling or human labeling.\n"]
flat = []
for f, opts in F.items():
    cg = Counter(r["labels"][f] for r in gold); ct = Counter(r["labels"][f] for r in tr)
    out += [f"## {f}\n", "| class | gold n | gold % | train n | train % | diff (pp) | gold 95% CI |", "|---|---|---|---|---|---|---|"]
    for o in sorted(opts, key=lambda o: -abs(cg[o] / len(gold) - ct[o] / len(tr))):
        pg, pt = cg[o] / len(gold), ct[o] / len(tr); lo, hi = wilson(cg[o], len(gold))
        star = "*" if not (lo <= pt <= hi) else ""
        out.append(f"| {o} | {cg[o]} | {100*pg:.1f} | {ct[o]} | {100*pt:.1f} | {100*(pg-pt):+.1f}{star} | {100*lo:.0f}-{100*hi:.0f} |")
        flat.append((abs(pg - pt), f, o, pg, pt, bool(star)))
    out.append("")
n_star = sum(1 for t in flat if t[5])
out += [f"## Resumo\n", f"{n_star} of {len(flat)} classes fall outside the gold 95% CI. The 10 largest absolute differences:\n", "| field | class | gold % | train % | diff (pp) | outside 95% CI |", "|---|---|---|---|---|---|"]
for _, f, o, pg, pt, s in sorted(flat, reverse=True)[:10]:
    out.append(f"| {f} | {o} | {100*pg:.1f} | {100*pt:.1f} | {100*(pg-pt):+.1f} | {'yes' if s else 'no'} |")
Path(a.out).write_text("\n".join(out), encoding="utf-8"); print("\n".join(out))
