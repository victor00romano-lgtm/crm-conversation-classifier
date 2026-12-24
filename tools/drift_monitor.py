#!/usr/bin/env python
"""Classifier drift monitor: compares the distribution of PREDICTED classes in a current window with a reference.

Runs on CPU, no GPU, on prediction files (results/<name>_preds.jsonl, field `raw`) or label files (field `labels`).
It does not say whether the model is wrong (impossible without new labels): it says inputs or behavior CHANGED and are worth a look.
Thresholds are SET before use (config.yaml, section `drift`): js_warn, js_alert (Jensen-Shannon divergence, base 2, 0 to 1),
max_invalid_rate and min_n (below it the field is informative only). With small n, JS is biased upward.

Usage:  python tools/drift_monitor.py --reference results/ref_preds.jsonl --current results/window_preds.jsonl
Ideal reference: predictions of the model ITSELF on an early production window; teacher training labels do NOT work
(gold and train already differ on several fields; comparing with them would alert by construction).
Exit 0 = ok/warning, 1 = alert, 2 = invalid input.
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import yaml

DEFAULTS = {"js_warn": 0.10, "js_alert": 0.20, "max_invalid_rate": 0.02, "min_n": 100}


def parse_obj(raw):
    try:
        s, e = raw.index("{"), raw.rindex("}") + 1
        d = json.loads(raw[s:e])
        return d if isinstance(d, dict) else None
    except Exception:
        return None


def load_rows(path):
    p = Path(path)
    if not p.exists():
        sys.exit(f"file not found: {p}")
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if isinstance(r.get("labels"), dict):
            out.append(r["labels"])
        else:
            out.append(parse_obj(r.get("raw") or ""))
    return out


def js_divergence(p, q):
    keys = set(p) | set(q)
    def kl(a, b):
        return sum(a[k] * math.log2(a[k] / b[k]) for k in keys if a.get(k, 0) > 0)
    m = {k: 0.5 * (p.get(k, 0) + q.get(k, 0)) for k in keys}
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def dist(rows, field, classes):
    vals = [r.get(field) for r in rows if r]
    vals = [v if v in classes else "<fora_do_esquema>" for v in vals]
    n = len(vals)
    c = Counter(vals)
    return ({k: v / n for k, v in c.items()} if n else {}), n


def compare(ref_rows, cur_rows, cfg):
    th = {**DEFAULTS, **(cfg.get("drift") or {})}
    inv = sum(1 for r in cur_rows if not r) / max(1, len(cur_rows))
    report = {"n_ref": len(ref_rows), "n_atual": len(cur_rows), "invalido_atual": inv, "limiares": th, "campos": {}, "alertas": [], "avisos": []}
    if inv > th["max_invalid_rate"]:
        report["alertas"].append(f"invalid JSON {inv:.3f} > {th['max_invalid_rate']}")
    for f, classes in cfg["task"]["fields"].items():
        pr, nr = dist(ref_rows, f, classes)
        pc, nc = dist(cur_rows, f, classes)
        if not nr or not nc:
            continue
        js = js_divergence(pr, pc)
        shift = max((abs(pc.get(k, 0) - pr.get(k, 0)), k) for k in set(pr) | set(pc))
        row = {"js": js, "maior_mudanca": {"classe": shift[1], "delta": shift[0]}, "n_ref": nr, "n_atual": nc,
               "so_informativo": min(nr, nc) < th["min_n"]}
        report["campos"][f] = row
        if not row["so_informativo"]:
            if js >= th["js_alert"]:
                report["alertas"].append(f"{f}: JS {js:.3f} >= {th['js_alert']} (largest change in '{shift[1]}': {shift[0]:+.2f})")
            elif js >= th["js_warn"]:
                report["avisos"].append(f"{f}: JS {js:.3f} >= {th['js_warn']}")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True)
    ap.add_argument("--current", required=True)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    ref, cur = load_rows(a.reference), load_rows(a.current)
    if not ref or not cur:
        print("empty reference or window")
        return 2
    rep = compare(ref, cur, cfg)
    print(f"reference n={rep['n_ref']} | current n={rep['n_atual']} | invalid JSON in current window: {rep['invalido_atual']:.3f}")
    for f, r in rep["campos"].items():
        nota = "  (n pequeno: so informativo)" if r["so_informativo"] else ""
        print(f"  {f:18s} JS={r['js']:.3f}  maior mudanca: {r['maior_mudanca']['classe']} {r['maior_mudanca']['delta']:+.2f}{nota}")
    for x in rep["avisos"]:
        print("WARNING:", x)
    for x in rep["alertas"]:
        print("ALERT:", x)
    print("RESULT:", "ALERT" if rep["alertas"] else ("warning" if rep["avisos"] else "ok"))
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return 1 if rep["alertas"] else 0


if __name__ == "__main__":
    sys.exit(main())
