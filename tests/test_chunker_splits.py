import json
import subprocess
import sys
from pathlib import Path

import yaml

from conftest import ROOT, load_script

chunker = load_script("00b_prepare_chunks.py")


def test_consecutive_turns_become_one_line():
    msgs = [{"role": "CLIENTE", "text": "oi"}, {"role": "CLIENTE", "text": "tudo bem?"},
            {"role": "ATENDENTE", "text": "ola"}]
    assert chunker.build_lines(msgs, 1200) == ["CLIENTE: oi / tudo bem?", "ATENDENTE: ola"]


def test_long_line_keeps_start_and_end():
    # regression: it used to cut only the end and lose the outcome of the burst
    texto = "INICIO " + "x" * 3000 + " FIM-DA-RAJADA"
    out = chunker.build_lines([{"role": "ATENDENTE", "text": texto}], 1200)[0]
    assert "[...]" in out and out.startswith("ATENDENTE: INICIO") and out.endswith("FIM-DA-RAJADA")
    assert len(out) < 1300


def test_windows_overlap_and_terminate():
    lines = [f"CLIENTE: linha {i} " + "y" * 50 for i in range(30)]
    est = lambda s: len(s) // 4
    ws = chunker.windows(lines, budget=60, est=est, overlap=2)
    assert len(ws) > 1 and ws[0][-2:] == ws[1][:2]
    assert ws[-1][-1] == lines[-1]


def test_single_huge_line_does_not_hang():
    ws = chunker.windows(["CLIENTE: " + "z" * 5000, "ATENDENTE: ok"], budget=10, est=lambda s: len(s) // 4)
    assert len(ws) >= 1


def _write_splits_cfg(tmp_path, n_gold, n_train):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump({"data": {"dir": str(tmp_path / "data"), "n_gold": n_gold, "n_train": n_train, "seed": 7}}))
    (tmp_path / "data").mkdir(exist_ok=True)
    return cfg


def _run_splits(tmp_path, cfg):
    inp = tmp_path / "anon.jsonl"
    rows = [{"id": f"c{c}-1", "conversation_id": f"c{c}", "text": f"CLIENTE: texto sintetico {c} {k} " * 3, "part": 1, "n_parts": 1}
            for c in range(60) for k in range(3)]
    # distinct chunk ids within the conversation
    for i, r in enumerate(rows):
        r["id"] = f"{r['conversation_id']}-{i % 3 + 1}"
    inp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    p = subprocess.run([sys.executable, str(ROOT / "src" / "02_make_splits.py"), "--input", str(inp), "--config", str(cfg)],
                       capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 0, p.stderr
    d = tmp_path / "data"
    load = lambda n: [json.loads(x) for x in (d / n).read_text().splitlines() if x.strip()]
    return load("gold_unlabeled.jsonl"), load("train_unlabeled.jsonl")


def test_split_has_no_leakage_and_only_extends(tmp_path):
    cfg = _write_splits_cfg(tmp_path, n_gold=8, n_train=30)
    gold, train = _run_splits(tmp_path, cfg)
    conv = lambda rows: {r["conversation_id"] for r in rows}
    assert not (conv(gold) & conv(train))                # no conversation on both sides
    assert len(conv(gold)) == len(gold)                  # 1 chunk per conversation in gold
    gold_ids_1 = [r["id"] for r in gold]
    cfg2 = _write_splits_cfg(tmp_path, n_gold=12, n_train=30)  # raise gold
    gold2, train2 = _run_splits(tmp_path, cfg2)
    assert [r["id"] for r in gold2][:8] == gold_ids_1    # the first 8 do not change
    assert not (conv(gold2) & conv(train2))
