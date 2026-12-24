#!/usr/bin/env python
"""Compares SERVING variants of the same adapter: bf16 x fp8 weights x fp8 KV cache.

Nothing here trains or measures a GPU: it reads what the GPU run produced (results/<tag>-<variant>.json, results/bench_<...>.json,
results/<...>_preds.jsonl and outputs/vllm-<...>.log) and applies criteria set BEFORE the measurement (config.yaml: quant).
The ship gate (src/08_gate.py) stays the same; this only decides whether the quantization is acceptable.

Variants (file name = <tag>-<variant>): bf16 | fp8w | kvfp8 | fp8w-kvfp8
Criteria per variant (vs bf16): drop in point macro-F1 <= quant.max_macro_f1_drop; agreement of predictions
with bf16 (same items, primary field) >= quant.min_agreement_vs_bf16 (more sensitive than F1 with n=150);
and, if bf16 passes the gate, the variant must pass it too.

Usage: python tools/compare_variants.py --tag qwen3-4b        |   python tools/compare_variants.py --all
Output: markdown table on stdout + results/variants_<tag>.json.  Exit 0 ok, 1 failed, 2 bf16 missing.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import yaml

ORDER = ["bf16", "fp8w", "kvfp8", "fp8w-kvfp8", "onnxint4", "onnxint4-gpu", "hfcpu", "hffp16", "onnxfp16-gpu"]


def load_json(p):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def parse_raw(raw):
    try:
        s, e = raw.index("{"), raw.rindex("}") + 1
        d = json.loads(raw[s:e])
        return d if isinstance(d, dict) else None
    except Exception:
        return None


def read_preds(path):
    p = Path(path)
    if not p.exists():
        return None
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["id"]] = parse_raw(r.get("raw") or "")
    return out


def agreement(base, other, field):
    ids = list(base)
    if not ids:
        return None
    same_field = sum(1 for i in ids if base[i] and other.get(i) and base[i].get(field) == other[i].get(field))
    same_all = sum(1 for i in ids if base[i] and other.get(i) and base[i] == other[i])
    return {"n": len(ids), "campo_primario": same_field / len(ids), "todos_os_campos": same_all / len(ids)}


def kv_tokens(logpath):
    p = Path(logpath)
    if not p.exists():
        return None
    m = re.findall(r"GPU KV cache size:\s*([\d,\.]+)\s*tokens", p.read_text(errors="ignore"))
    return int(float(m[-1].replace(",", ""))) if m else None


def bench(path):
    b = load_json(path)
    if not b or not b.get("levels"):
        return None
    lv = b["levels"]
    one = next((x for x in lv if x.get("concurrency") == 1), None)
    best = max(lv, key=lambda x: x.get("msgs_per_s", 0))
    return {"msgs_per_s_max": best["msgs_per_s"], "em_concorrencia": best["concurrency"],
            "ttft_p50_s_c1": one["ttft_p50_s"] if one else None}


def evaluate(tag, rdir, odir, cfg):
    gate = cfg.get("gate", {})
    q = cfg.get("quant", {})
    max_drop = q.get("max_macro_f1_drop", 0.03)
    min_agr = q.get("min_agreement_vs_bf16", 0.95)
    base = load_json(rdir / f"{tag}-bf16.json")
    if base is None:
        return None
    bp = base["metrics"]["primary"]
    field = bp.get("field")
    base_preds = read_preds(rdir / f"{tag}-bf16_preds.jsonl")

    def passes(res):
        m = res["metrics"]
        return m["primary"]["macro_f1"] >= gate["min_macro_f1"] and m["json_valid"] >= gate["min_json_valid"]

    base_ok = passes(base)
    rows, failed = [], False
    for v in ORDER:
        res = base if v == "bf16" else load_json(rdir / f"{tag}-{v}.json")
        if res is None:
            continue
        m = res["metrics"]
        p = m["primary"]
        row = {"variante": v, "macro_f1": p["macro_f1"], "ic95": p["macro_f1_ci95"], "json_valid": m["json_valid"],
               "gate": passes(res), "kv_tokens": kv_tokens(odir / f"vllm-{tag}-{v}.log"),
               "bench": bench(rdir / f"bench_{tag}-{v}.json"), "queda_vs_bf16": None, "concordancia_vs_bf16": None,
               "motivos": []}
        if v != "bf16":
            row["queda_vs_bf16"] = bp["macro_f1"] - p["macro_f1"]
            preds = read_preds(rdir / f"{tag}-{v}_preds.jsonl")
            if base_preds is not None and preds is not None:
                row["concordancia_vs_bf16"] = agreement(base_preds, preds, field)
            if row["queda_vs_bf16"] > max_drop:
                row["motivos"].append(f"macro-F1 drop {row['queda_vs_bf16']:.3f} > {max_drop}")
            c = row["concordancia_vs_bf16"]
            if c is not None and c["campo_primario"] < min_agr:
                row["motivos"].append(f"agreement {c['campo_primario']:.3f} < {min_agr}")
            if c is None:
                row["motivos"].append("no preds to measure agreement (only the F1 drop was checked)")
            if base_ok and not row["gate"]:
                row["motivos"].append("bf16 passes the gate and this variant does not")
            failed |= any(not x.startswith("no preds") for x in row["motivos"])
        rows.append(row)
    return {"tag": tag, "field": field, "n": base["metrics"]["n"], "criterios": {"max_macro_f1_drop": max_drop,
            "min_agreement_vs_bf16": min_agr}, "bf16_passa_gate": base_ok, "variantes": rows, "failed": failed}


def table(rep):
    L = [f"### {rep['tag']} (field `{rep['field']}`, n={rep['n']}; criteria: drop <= "
         f"{rep['criterios']['max_macro_f1_drop']}, agreement >= {rep['criterios']['min_agreement_vs_bf16']})", "",
         "| variant | macro-F1 (95% CI) | drop | agreement (field / all) | json | gate | KV (tokens) | max msgs/s | verdict |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rep["variantes"]:
        c = r["concordancia_vs_bf16"]
        conc = f"{c['campo_primario']:.3f} / {c['todos_os_campos']:.3f}" if c else "-"
        drop = f"{r['queda_vs_bf16']:+.3f}" if r["queda_vs_bf16"] is not None else "-"
        b = r["bench"]
        ver = "referencia" if r["variante"] == "bf16" else ("FAIL: " + "; ".join(r["motivos"]) if
                                                           [x for x in r["motivos"] if not x.startswith("no preds")]
                                                           else "ok" + (" (" + r["motivos"][0] + ")" if r["motivos"] else ""))
        L.append(f"| {r['variante']} | {r['macro_f1']:.3f} ({r['ic95'][0]:.3f}-{r['ic95'][1]:.3f}) | {drop} | {conc} | "
                 f"{r['json_valid']:.3f} | {'ok' if r['gate'] else 'fail'} | {r['kv_tokens'] or '-'} | "
                 f"{b['msgs_per_s_max'] if b else '-'} | {ver} |")
    L.append("")
    L.append("With small n the F1 confidence interval is wide: a difference smaller than that is NOT proof of equivalence. "
             "Paired agreement with bf16 is the most sensitive test.")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag")
    ap.add_argument("--all", action="store_true", help="all tags with results/<tag>-bf16.json")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--outputs-dir", default="outputs")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    rdir, odir = Path(a.results_dir), Path(a.outputs_dir)
    if a.all:
        tags = sorted(p.name[: -len("-bf16.json")] for p in rdir.glob("*-bf16.json") if not p.name.startswith("bench_"))
    elif a.tag:
        tags = [a.tag]
    else:
        ap.error("use --tag or --all")
    if not tags:
        print("no results/*-bf16.json: nothing to compare (public/synthetic repository)")
        return 0
    code = 0
    for t in tags:
        rep = evaluate(t, rdir, odir, cfg)
        if rep is None:
            print(f"{t}: results/{t}-bf16.json (the reference) is missing")
            code = max(code, 2)
            continue
        (rdir / f"variants_{t}.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        print(table(rep))
        print()
        code = max(code, 1 if rep["failed"] else 0)
    return code


if __name__ == "__main__":
    sys.exit(main())
