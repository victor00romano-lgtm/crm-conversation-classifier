"""drift_monitor: no change = ok; shifted distribution = alert; broken JSON = alert; small n = informative only."""
import json
import random
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["a", "b", "c"]


def _write(path, weights, n, seed, broken=0.0):
    rnd = random.Random(seed)
    rows = []
    for i in range(n):
        raw = "lixo sem json" if rnd.random() < broken else json.dumps({"campo": rnd.choices(CLASSES, weights)[0]})
        rows.append(json.dumps({"id": str(i), "raw": raw}))
    path.write_text("\n".join(rows))


def _run(tmp_path, ref_w, cur_w, n_ref=2000, n_cur=2000, broken=0.0):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"task": {"fields": {"campo": CLASSES}},
                                   "drift": {"js_warn": 0.05, "js_alert": 0.15, "max_invalid_rate": 0.02, "min_n": 100}}))
    ref, cur = tmp_path / "ref.jsonl", tmp_path / "cur.jsonl"
    _write(ref, ref_w, n_ref, 1)
    _write(cur, cur_w, n_cur, 2, broken)
    p = subprocess.run([sys.executable, str(ROOT / "tools" / "drift_monitor.py"), "--reference", str(ref),
                        "--current", str(cur), "--config", str(cfg)], capture_output=True, text=True)
    return p.returncode, p.stdout


def test_no_change_is_ok(tmp_path):
    code, out = _run(tmp_path, [0.6, 0.3, 0.1], [0.6, 0.3, 0.1])
    assert code == 0 and "RESULT: ok" in out


def test_shifted_distribution_alerts(tmp_path):
    code, out = _run(tmp_path, [0.6, 0.3, 0.1], [0.1, 0.3, 0.6])
    assert code == 1 and "ALERT" in out


def test_broken_json_alerts(tmp_path):
    code, out = _run(tmp_path, [0.6, 0.3, 0.1], [0.6, 0.3, 0.1], broken=0.2)
    assert code == 1 and "invalid JSON" in out


def test_small_n_is_informative_only(tmp_path):
    code, out = _run(tmp_path, [0.6, 0.3, 0.1], [0.1, 0.3, 0.6], n_cur=50)
    assert code == 0 and "so informativo" in out
