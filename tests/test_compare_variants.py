"""compare_variants: accepts an equivalent quantization; rejects an F1 drop or low agreement; requires bf16."""
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def _res(f1, jv=0.99):
    return {"metrics": {"n": 10, "json_valid": jv, "primary": {"field": "intencao", "macro_f1": f1,
                                                                "macro_f1_ci95": [f1 - 0.1, f1 + 0.1]}}}


def _preds(path, labels):
    rows = [{"id": str(i), "gold": {}, "raw": json.dumps({"intencao": lab})} for i, lab in enumerate(labels)]
    path.write_text("\n".join(json.dumps(r) for r in rows))


def _run(tmp_path, f1_fp8, labels_fp8, with_bf16=True):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"gate": {"min_macro_f1": 0.65, "min_json_valid": 0.98},
                                   "quant": {"max_macro_f1_drop": 0.03, "min_agreement_vs_bf16": 0.95}}))
    rd = tmp_path / "results"
    rd.mkdir()
    base = ["compra"] * 10
    if with_bf16:
        (rd / "t-bf16.json").write_text(json.dumps(_res(0.70)))
        _preds(rd / "t-bf16_preds.jsonl", base)
    (rd / "t-fp8w.json").write_text(json.dumps(_res(f1_fp8)))
    _preds(rd / "t-fp8w_preds.jsonl", labels_fp8)
    p = subprocess.run([sys.executable, str(ROOT / "tools" / "compare_variants.py"), "--tag", "t", "--config", str(cfg),
                        "--results-dir", str(rd), "--outputs-dir", str(tmp_path)], capture_output=True, text=True)
    return p.returncode, p.stdout


def test_equivalent_variant_passes(tmp_path):
    code, out = _run(tmp_path, 0.69, ["compra"] * 10)
    assert code == 0 and "ok" in out


def test_f1_drop_fails(tmp_path):
    code, out = _run(tmp_path, 0.60, ["compra"] * 10)
    assert code == 1 and "drop" in out


def test_low_agreement_fails(tmp_path):
    code, out = _run(tmp_path, 0.70, ["compra"] * 8 + ["outro"] * 2)
    assert code == 1 and "agreement" in out


def test_missing_bf16_exits_2(tmp_path):
    code, _ = _run(tmp_path, 0.70, ["compra"] * 10, with_bf16=False)
    assert code == 2


def test_int4_variant_is_listed(tmp_path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"gate": {"min_macro_f1": 0.65, "min_json_valid": 0.98},
                                   "quant": {"max_macro_f1_drop": 0.03, "min_agreement_vs_bf16": 0.95}}))
    rd = tmp_path / "results"
    rd.mkdir()
    (rd / "t-bf16.json").write_text(json.dumps(_res(0.70)))
    _preds(rd / "t-bf16_preds.jsonl", ["compra"] * 10)
    (rd / "t-onnxint4.json").write_text(json.dumps(_res(0.55)))
    _preds(rd / "t-onnxint4_preds.jsonl", ["compra"] * 6 + ["outro"] * 4)
    p = subprocess.run([sys.executable, str(ROOT / "tools" / "compare_variants.py"), "--tag", "t", "--config", str(cfg),
                        "--results-dir", str(rd), "--outputs-dir", str(tmp_path)], capture_output=True, text=True)
    assert p.returncode == 1 and "onnxint4" in p.stdout
