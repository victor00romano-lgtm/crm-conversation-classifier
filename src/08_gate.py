#!/usr/bin/env python
"""Ship gate: fails (exit 1) if the result is below the thresholds in config.yaml.
If the thresholds are still null, fails with exit 2 (set them BEFORE seeing the result).

Usage: python src/08_gate.py --results results/latest_eval.json
"""
import argparse
import json
import sys

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/latest_eval.json")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    gate = cfg.get("gate", {})
    if gate.get("min_macro_f1") is None or gate.get("min_json_valid") is None:
        print("GATE: set gate.min_macro_f1 and gate.min_json_valid in config.yaml.")
        sys.exit(2)

    res = json.load(open(args.results, encoding="utf-8"))
    m = res["metrics"]
    p = m["primary"]
    lo, hi = p["macro_f1_ci95"]
    checks = [
        ("macro_f1 (ponto)", p["macro_f1"], gate["min_macro_f1"]),
        ("json_valid", m["json_valid"], gate["min_json_valid"]),
    ]
    ok = True
    print(f"model: {res.get('name')}  n={m['n']}  macro-F1 95% CI=({lo:.3f}, {hi:.3f})")
    for name, val, thr in checks:
        passed = val >= thr
        ok &= passed
        print(f"  {'OK  ' if passed else 'FAIL'} {name}: {val:.3f} (minimum {thr})")
    if lo < gate["min_macro_f1"]:
        print("  warning: the lower bound of the 95% CI is below the threshold; the gain may be noise.")
    print("GATE:", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
