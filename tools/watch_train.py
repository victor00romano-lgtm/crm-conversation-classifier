#!/usr/bin/env python
"""Follows a training run: reads <folder>/train_log.jsonl (written by src/06_qlora_sft.py).
Usage:  python tools/watch_train.py outputs/qlora-run1            # summary of what already happened
        python tools/watch_train.py outputs/qlora-run1 --follow   # refreshes every 10 s (Ctrl+C quits)
        python tools/watch_train.py outputs/qlora-run1 --gpu      # includes nvidia-smi
Tip: run this in another tmux pane while training runs in the first.
"""
import argparse, json, shutil, subprocess, time
from pathlib import Path


def load(path):
    rows = []
    if path.exists():
        for l in path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                try:
                    rows.append(json.loads(l))
                except json.JSONDecodeError:
                    pass  # line still being written
    return rows


def spark(vals, width=40):
    if not vals:
        return ""
    if len(vals) > width:
        step = len(vals) / width
        vals = [vals[int(i * step)] for i in range(width)]
    lo, hi = min(vals), max(vals)
    bars = "▁▂▃▄▅▆▇█"
    return "".join(bars[0 if hi == lo else int((v - lo) / (hi - lo) * 7)] for v in vals)


def report(d, gpu):
    rows = load(d / "train_log.jsonl")
    logs = [r for r in rows if r.get("evento") == "log"]
    if not rows:
        print(f"no {d / 'train_log.jsonl'} yet (training has not started logging).")
        return
    ini = next((r for r in rows if r.get("evento") == "inicio"), {})
    fim = next((r for r in rows if r.get("evento") == "fim"), None)
    print(f"training in {d} | {ini.get('gpu', '?')} | {ini.get('max_steps', '?')} steps | " + ("TERMINADO" if fim else "in progress"))
    if logs:
        last = logs[-1]
        losses = [r["loss"] for r in logs]
        print(f"step {last['step']}/{last['max_steps']} ({100 * last['step'] / last['max_steps']:.0f}%) | epoch {last['epoch']:.2f} | "
              f"elapsed {last['elapsed_s'] // 60}min | ~{(last['eta_s'] or 0) // 60}min left | GPU max {last['gpu_mem_gb']} GB")
        print(f"loss: inicio {losses[0]:.4f} -> agora {losses[-1]:.4f} (min {min(losses):.4f})")
        print("      " + spark(losses))
        accs = [r["token_acc"] for r in logs if r.get("token_acc") is not None]
        if accs:
            print(f"token accuracy: {accs[0]:.3f} -> {accs[-1]:.3f}")
        warn = []
        if any(l != l for l in losses):
            warn.append("loss is NaN: stop the training")
        if len(losses) >= 10 and min(losses[-5:]) > min(losses[:5]) * 0.98:
            warn.append("loss barely dropped since the start: check the rendered example and the completion-only loss")
        if len(losses) >= 4 and losses[-1] > 2 * min(losses):
            warn.append("loss rose far above the minimum: lr too high?")
        for w in warn:
            print("ATENCAO:", w)
        for r in logs[-5:]:
            print(f"  passo {r['step']:>5}  loss {r['loss']:.4f}  gnorm {r.get('grad_norm') or 0:.2f}  lr {r.get('lr') or 0:.2e}")
    ck = [r for r in rows if r.get("evento") == "checkpoint"]
    if ck:
        print(f"checkpoints: {len(ck)} (last at step {ck[-1]['step']})")
    if gpu and shutil.which("nvidia-smi"):
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
        print("GPU (util %, mem used, mem total, temp):", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--follow", action="store_true")
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    d = Path(a.dir)
    while True:
        if a.follow:
            print("\033[2J\033[H", end="")
        report(d, a.gpu)
        if not a.follow:
            break
        time.sleep(10)
