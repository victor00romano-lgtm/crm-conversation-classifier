#!/usr/bin/env python
"""Round 2 metrics: per run and per group (mean over seeds), without printing conversation text.

Gate: mean macro-F1 of the 6 fields >= 0.60 on the reference set, valid JSON >= 0.98.
Writes to results/: round2_metrics.csv (per field), round2_by_class.csv, round2_disagreements.csv.

  python tools/summarize_round2.py results/round2-*_preds.jsonl
"""
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import clean_pred, is_fully_valid, load_config, macro_f1, strict_parse  # noqa: E402

cfg = load_config(ROOT / "config.yaml")
campos = cfg["task"]["fields"]


def media6(gold, preds):
    return statistics.mean(macro_f1([g[k] for g in gold], [p.get(k) for p in preds], v) for k, v in campos.items())


def kappa(y, q):
    n = len(y)
    po = sum(a == b for a, b in zip(y, q)) / n
    cy, cq = Counter(y), Counter(q)
    pe = sum(cy[c] * cq[c] for c in cy) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def ic95(gold, preds, n_boot=1000):
    rng, n, xs = random.Random(0), len(gold), []
    for _ in range(n_boot):
        ix = [rng.randrange(n) for _ in range(n)]
        xs.append(media6([gold[i] for i in ix], [preds[i] for i in ix]))
    xs.sort()
    return xs[int(0.025 * n_boot)], xs[int(0.975 * n_boot) - 1]


def grupo(nome):
    return re.sub(r"-s\d+", "", nome)


metricas = ["run,field,macro_f1,accuracy,kappa"]
classes = ["run,field,class,precision,recall,f1,support"]
erros = ["run,id,field,gold,model"]
grupos = defaultdict(list)
conf = defaultdict(Counter)

for p in sys.argv[1:]:
    with open(p, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    nome = Path(p).name.replace("_preds.jsonl", "")
    crus = [clean_pred(strict_parse(r["raw"]), cfg) for r in rows]
    preds = [q or {} for q in crus]
    gold = [r["gold"] for r in rows]
    por_campo = {}
    for k, permitidos in campos.items():
        y, q = [g[k] for g in gold], [x.get(k) or "invalid" for x in preds]
        por_campo[k] = (macro_f1(y, q, permitidos), sum(a == b for a, b in zip(y, q)) / len(y), kappa(y, q))
        metricas.append(f"{nome},{k}," + ",".join(f"{v:.4f}" for v in por_campo[k]))
        for c in permitidos:
            vp = sum(a == c and b == c for a, b in zip(y, q))
            prec = vp / q.count(c) if q.count(c) else 0.0
            rev = vp / y.count(c) if y.count(c) else 0.0
            f1 = 2 * prec * rev / (prec + rev) if prec + rev else 0.0
            classes.append(f"{nome},{k},{c},{prec:.4f},{rev:.4f},{f1:.4f},{y.count(c)}")
        for r, a, b in zip(rows, y, q):
            if a != b:
                erros.append(f"{nome},{r['id']},{k},{a},{b}")
                if nome.endswith("-final"):
                    conf[grupo(nome)][(k, a, b)] += 1
    r6 = {
        "media_f1": statistics.mean(v[0] for v in por_campo.values()),
        "acuracia": statistics.mean(v[1] for v in por_campo.values()),
        "kappa": statistics.mean(v[2] for v in por_campo.values()),
        "exato": sum(all(x.get(k) == g[k] for k in campos) for x, g in zip(preds, gold)) / len(rows),
        "json": sum(is_fully_valid(x) for x in crus) / len(rows),
    }
    grupos[grupo(nome)].append(r6)
    lo, hi = ic95(gold, preds)
    print(f"\n{nome}: mean F1 {r6['media_f1']:.3f} (95% CI {lo:.3f}-{hi:.3f}) acc {r6['acuracia']:.3f} "
          f"kappa {r6['kappa']:.3f} exato {r6['exato']:.3f} json {r6['json']:.3f}")
    for k, (f1, acc, kp) in por_campo.items():
        print(f"    {k:18s} F1 {f1:.3f}  acc {acc:.3f}  kappa {kp:.3f}")

print("\n=== GROUPS (the gate applies to the MEAN over seeds on the reference set) ===")
for g, v in sorted(grupos.items()):
    m = {k: statistics.mean(x[k] for x in v) for k in v[0]}
    f = [x["media_f1"] for x in v]
    gate = ("PASSA" if m["media_f1"] >= 0.60 and m["json"] >= 0.98 else "FAIL") if g.endswith("final") else "(not the gate)"
    print(f"{g:30s} n={len(v)} F1 {m['media_f1']:.3f} [{min(f):.3f}-{max(f):.3f}] acc {m['acuracia']:.3f} "
          f"kappa {m['kappa']:.3f} exato {m['exato']:.3f} json {m['json']:.3f} {gate}")

print("\n=== 10 most common confusions on the reference set (gold -> model, summed over seeds) ===")
for g, c in sorted(conf.items()):
    print(g)
    for (k, a, b), n in c.most_common(10):
        print(f"    {k}: {a} -> {b}: {n}")

for arq, linhas in (("metricas", metricas), ("por_classe", classes), ("discrepancias", erros)):
    (ROOT / f"results/round2_{arq}.csv").write_text("\n".join(linhas) + "\n", encoding="utf-8")
print("\nCSVs in results/round2_{metrics,by_class,disagreements}.csv")
