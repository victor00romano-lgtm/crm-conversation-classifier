"""The gate decides the ship. Fails on purpose without thresholds; rejects a bad model; accepts a good one."""
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def run_gate(tmp_path, gate_cfg, macro_f1=0.8, ci=(0.7, 0.9), json_valid=0.99):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"gate": gate_cfg}))
    res = tmp_path / "res.json"
    res.write_text(json.dumps({"name": "modelo-sintetico", "metrics": {
        "n": 150, "json_valid": json_valid, "primary": {"macro_f1": macro_f1, "macro_f1_ci95": list(ci)}}}))
    p = subprocess.run([sys.executable, str(ROOT / "src" / "08_gate.py"), "--results", str(res), "--config", str(cfg)],
                       capture_output=True, text=True)
    return p.returncode, p.stdout


def test_sem_limiares_falha_de_proposito(tmp_path):
    code, out = run_gate(tmp_path, {"min_macro_f1": None, "min_json_valid": None})
    assert code == 2 and "set gate" in out


def test_modelo_bom_passa(tmp_path):
    code, out = run_gate(tmp_path, {"min_macro_f1": 0.7, "min_json_valid": 0.95})
    assert code == 0 and "PASSED" in out


def test_bad_model_fails(tmp_path):
    code, out = run_gate(tmp_path, {"min_macro_f1": 0.7, "min_json_valid": 0.95}, macro_f1=0.5, ci=(0.4, 0.6))
    assert code == 1 and "FAILED" in out


def test_invalid_json_fails_even_with_high_f1(tmp_path):
    code, _ = run_gate(tmp_path, {"min_macro_f1": 0.7, "min_json_valid": 0.95}, json_valid=0.80)
    assert code == 1
