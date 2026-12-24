#!/usr/bin/env python
"""Compares two gold sets (v1 = official, v2 = second annotator) and the models on both. CPU only, read only.

  python tools/compare_golds.py --gold-b data/gold_v2.jsonl

Outputs (primary field): agreement and Cohen's kappa between annotators; "human ceiling" (F1 of v1 as a prediction of v2 and
vice versa); F1 of each model on v1, on v2 and on the intersection where the annotators agree, with paired differences
(bootstrap, same indices). The OFFICIAL GATE stays on v1 (set beforehand). v2 is complementary; the intersection is a
selected subset (tends to easier items) and is labeled as such. It does not decide which annotator is right.
"""
import argparse
import json
import random
import sys
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import clean_pred, load_config, macro_f1, read_jsonl, strict_parse  # noqa: E402

MODELOS = ["qwen3-1.7b-zeroshot", "qwen3-4b-zeroshot", "qwen3-1.7b-bf16", "qwen3-4b-bf16",
           "qwen3-1.7b-fp8w", "qwen3-4b-fp8w"]


def kappa(a, b):
    n = len(a)
    if n == 0:
        return 0.0
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in set(ca) | set(cb))
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def ic_pareado(fn, gold_a, gold_b, pred, n_boot, seed=0):
    rng = random.Random(seed)
    n = len(gold_a)
    ds = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        ds.append(fn([gold_b[i] for i in idx], [pred[i] for i in idx]) - fn([gold_a[i] for i in idx], [pred[i] for i in idx]))
    ds.sort()
    k = len(ds)
    return [round(ds[int(0.025 * k)], 4), round(ds[int(0.975 * k) - 1], 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--gold-a", default=str(ROOT / "data" / "gold.jsonl"))
    ap.add_argument("--gold-b", default=str(ROOT / "data" / "gold_v2.jsonl"))
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    ap.add_argument("--teacher", default=str(ROOT / "data" / "gold_teacher.jsonl"))
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()

    cfg = load_config(a.config)
    field = cfg["task"]["primary_field"]
    classes = cfg["task"]["fields"][field]
    A = {r["id"]: r["labels"][field] for r in read_jsonl(a.gold_a)}
    B = {r["id"]: r["labels"][field] for r in read_jsonl(a.gold_b)}
    ids = sorted(set(A) & set(B))
    if set(A) != set(B):
        print(f"WARNING: different ids (only in v1: {len(set(A) - set(B))}, only in v2: {len(set(B) - set(A))}); using the {len(ids)} in common")
    ya, yb = [A[i] for i in ids], [B[i] for i in ids]
    f = lambda y, p: macro_f1(y, p, classes)  # noqa: E731
    conc = sum(1 for x, y in zip(ya, yb) if x == y) / len(ids)
    rep = {"n": len(ids), "field": field,
           "anotadores": {"concordancia": round(conc, 4), "kappa": round(kappa(ya, yb), 4),
                          "teto_humano_f1_v1_como_previsao_de_v2": round(f(yb, ya), 4),
                          "teto_humano_f1_v2_como_previsao_de_v1": round(f(ya, yb), 4),
                          "suporte_v1": dict(Counter(ya)), "suporte_v2": dict(Counter(yb)),
                          "pares_discordantes_v1_para_v2": {f"{x}->{y}": c for (x, y), c in Counter(
                              (x, y) for x, y in zip(ya, yb) if x != y).most_common()}},
           "modelos": {}}
    concordam = [k for k, (x, y) in enumerate(zip(ya, yb)) if x == y]
    rdir = Path(a.results_dir)
    fontes = {m: rdir / f"{m}_preds.jsonl" for m in MODELOS}
    if Path(a.teacher).exists():
        t = {r["id"]: r["labels"][field] for r in read_jsonl(a.teacher)}
        preds_t = [t.get(i, "__invalid__") for i in ids]
    else:
        preds_t = None
    cand = {}
    for m, p in fontes.items():
        if p.exists():
            d = {}
            for r in read_jsonl(p):
                q = clean_pred(strict_parse(r["raw"]), cfg)
                d[r["id"]] = q[field] if q and q.get(field) is not None else "__invalid__"
            cand[m] = [d.get(i, "__invalid__") for i in ids]
    if preds_t is not None:
        cand["teacher"] = preds_t
    for m, pr in cand.items():
        e = {"f1_v1": round(f(ya, pr), 4), "f1_v2": round(f(yb, pr), 4),
             "dif_v2_menos_v1": round(f(yb, pr) - f(ya, pr), 4),
             "ic95_dif_pareado": ic_pareado(f, ya, yb, pr, a.n_boot),
             "acc_v1": round(sum(1 for x, y in zip(ya, pr) if x == y) / len(ids), 4),
             "acc_v2": round(sum(1 for x, y in zip(yb, pr) if x == y) / len(ids), 4)}
        if concordam:
            e["f1_interseccao"] = round(f([ya[k] for k in concordam], [pr[k] for k in concordam]), 4)
        rep["modelos"][m] = e
    rep["n_interseccao"] = len(concordam)

    out = Path(rdir / f"comparacao_golds_{date.today():%Y%m%d}")
    out.with_suffix(".json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    an = rep["anotadores"]
    L = [f"## v1 (oficial) vs v2 (segundo anotador) - `{field}`, n={len(ids)}", "",
         f"Agreement {an['concordancia']:.3f} | Cohen's kappa {an['kappa']:.3f} | human ceiling (macro-F1 of one annotator against the other): "
         f"{an['teto_humano_f1_v1_como_previsao_de_v2']:.3f} / {an['teto_humano_f1_v2_como_previsao_de_v1']:.3f}", "",
         "| model | F1 on v1 (official gate) | F1 on v2 (post hoc) | v2 - v1 (paired 95% CI) | F1 only where they agree (n=" + str(len(concordam)) + ", selected subset) |",
         "|---|---|---|---|---|"]
    for m, e in rep["modelos"].items():
        L.append(f"| {m} | {e['f1_v1']:.3f} | {e['f1_v2']:.3f} | {e['dif_v2_menos_v1']:+.3f} [{e['ic95_dif_pareado'][0]:+.3f}, "
                 f"{e['ic95_dif_pareado'][1]:+.3f}] | {e.get('f1_interseccao', '-')} |")
    L += ["", "Pares discordantes (v1 -> v2): " + json.dumps(an["pares_discordantes_v1_para_v2"], ensure_ascii=False)]
    out.with_suffix(".md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
