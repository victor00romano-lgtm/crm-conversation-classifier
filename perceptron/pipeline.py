#!/usr/bin/env python
"""Cheap MLP in ONE command, same design as the LLM: trains on the 2k TEACHER items and evaluates on the whole GOLD set (never trains on gold).

  python pipeline.py                    # real data from ../ (run LOCALLY, CPU)
  python pipeline.py --synthetic        # SYNTHETIC data: only checks the code (no number counts)
  python pipeline.py --no-fail          # no simulated crash      | --no-rl: skips the REINFORCE demonstration

Steps:
 1. NO training: references on gold = majority class and the MLP with its initial weights.
 2. TRAINING on the 2k with a simulated CRASH: a worker process trains and saves a checkpoint (model + optimizer) every --ckpt-every epochs;
    at epoch --fail-at-epoch it dies (code 137) before saving; the supervisor relaunches it and it resumes from the last checkpoint.
    Then a clean run checks that the final model is identical (predictions and weights).
 3. WITH training: per-field F1 on gold, 95% CI of the main field, delta against the references (paired bootstrap), per-class recall and
    reward hacking monitor (symptoms, not proof).
 4. (default) REINFORCE with a proxy reward, the controlled hack demonstration (mlp_lab.cmd_hack); the flaw in the 'acc' reward is PLANTED.

Gold is measured every epoch only for DIAGNOSIS (curve); no epoch or hyperparameter choice uses those numbers: report the final model.
Fine-tuning the MLP with gold in folds is still in `python mlp_lab.py finetune` (not comparable to the LLM).
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import mlp_lab as L
from mlp_lab import (Data, MultiHead, boot_ci, load_fields, macro_f1, make_synthetic, predict, read_jsonl, seed_all,
                     table)


def add_args(ap):
    ap.add_argument("--config", default="../config.yaml")
    ap.add_argument("--train", default="../data/train_labeled.jsonl")
    ap.add_argument("--gold", default="../data/gold.jsonl")
    ap.add_argument("--teacher-gold", default="../data/gold_teacher.jsonl", help="context only (teacher on gold)")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--primary", default="intencao")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ckpt-every", type=int, default=5)
    ap.add_argument("--fail-at-epoch", type=int, default=None, help="epoch at which the crash is simulated (default: epochs//2+1)")
    ap.add_argument("--no-fail", action="store_true")
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--no-verify", action="store_true", help="skip the clean verification run")
    ap.add_argument("--seeds", type=int, default=5)       # REINFORCE (cmd_hack)
    ap.add_argument("--rl-epochs", type=int, default=15)
    ap.add_argument("--rl-lr", type=float, default=5e-4)
    ap.add_argument("--no-rl", action="store_true")
    ap.add_argument("--out", default="results")
    ap.add_argument("--worker", action="store_true")      # internal
    ap.add_argument("--args-file", default=None)          # internal


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.o = sys.__stdout__

    def write(self, s):
        self.o.write(s); self.f.write(s)

    def flush(self):
        self.o.flush(); self.f.flush()


def load_data(a):
    fields = load_fields(a.config)
    if a.synthetic:
        train, gold = make_synthetic(fields)
    else:
        train = [r for r in read_jsonl(a.train) if r.get("labels")]
        gold = read_jsonl(a.gold)
        tc = {r["id"].rsplit("-", 1)[0] for r in train}
        gc = {r["id"].rsplit("-", 1)[0] for r in gold}
        if tc & gc:
            sys.exit(f"{len(tc & gc)} conversations appear in both train and gold: leakage. Fix the splits.")
    return fields, train, gold, Data(fields, train, gold)


def atomic_save(obj, path):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def init_model(D, seed):
    seed_all(seed)
    return MultiHead(D.Xtr.shape[1], D.ncls, 256)


# ------------------------------------------------------------------ worker (separate process, may "crash")
def worker(a):
    torch.set_num_threads(a.threads)
    ck = Path(a.ckpt_dir)
    _, _, _, D = load_data(a)
    j = D.names.index(a.primary)
    m = init_model(D, a.seed)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    losses = [nn.CrossEntropyLoss() for _ in D.ncls]
    state, marker = ck / "state.pt", ck / ".failed_once"
    start, hist = 0, []
    if state.exists():
        s = torch.load(state)
        m.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); start, hist = s["epoch"], s["hist"]
        print(f"[worker] resuming from the checkpoint of epoch {start}", flush=True)
    n = D.Xtr.shape[0]
    yg = D.Ygo[:, j].tolist()
    for ep in range(start, a.epochs):
        m.train()
        torch.manual_seed(a.seed * 100000 + ep)  # batch order and dropout depend only on the epoch: identical after resuming
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, a.bs):
            b = perm[i:i + a.bs]
            out = m(D.Xtr[b])
            loss = sum(l(o, D.Ytr[b, jj]) for jj, (l, o) in enumerate(zip(losses, out)))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.detach()) * len(b)
        Ptr, Pgo = predict(m, D.Xtr), predict(m, D.Xgo)
        hist.append({"epoch": ep + 1, "loss": tot / n,
                     "train_acc": float((Ptr[:, j] == D.Ytr[:, j]).float().mean()),   # agreement with the teacher
                     "gold_acc": float(np.mean([u == v for u, v in zip(yg, Pgo[:, j].tolist())])),
                     "gold_macro_f1": macro_f1(yg, Pgo[:, j].tolist(), D.ncls[j])})
        if a.fail_at_epoch is not None and ep + 1 == a.fail_at_epoch and not marker.exists():
            marker.write_text("1")
            print(f"[worker] SIMULATED CRASH at epoch {ep + 1}: the process dies before saving a checkpoint", flush=True)
            os._exit(137)
        if (ep + 1) % a.ckpt_every == 0 or ep + 1 == a.epochs:
            atomic_save({"model": m.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1, "hist": hist}, state)
            print(f"[worker] epoch {ep + 1}/{a.epochs}: checkpoint saved", flush=True)
    atomic_save({"model": m.state_dict(), "hist": hist}, ck / "final.pt")
    print("[worker] training finished", flush=True)


# ------------------------------------------------------------------ supervisor
def log_event(path, ev):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(ev) + "\n")


def run_worker(a, ck, fail_at, events, label):
    ck = Path(ck); ck.mkdir(parents=True, exist_ok=True)
    wargs = dict(vars(a)); wargs.update(ckpt_dir=str(ck), fail_at_epoch=fail_at)
    af = ck / "args.json"; af.write_text(json.dumps(wargs))
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    attempt = 0
    while True:
        attempt += 1
        t0 = time.time()
        r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", "--args-file", str(af)],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                           errors="replace", env=env)
        print(r.stdout.rstrip())
        log_event(events, {"run": label, "attempt": attempt, "returncode": r.returncode, "seconds": round(time.time() - t0, 1)})
        if r.returncode == 0:
            return attempt
        if attempt > a.max_retries:
            sys.exit(f"[supervisor] {label}: the worker failed {attempt} times (last code {r.returncode}). See the output above.")
        print(f"[supervisor] {label}: worker crashed (code {r.returncode}); relaunching and resuming from the last checkpoint "
              f"(attempt {attempt + 1} of {a.max_retries + 1})")


def paired_boot(y, p0, p1, n_cls, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    y, p0, p1 = np.array(y), np.array(p0), np.array(p1)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d.append(macro_f1(y[i].tolist(), p1[i].tolist(), n_cls) - macro_f1(y[i].tolist(), p0[i].tolist(), n_cls))
    d = np.array(d)
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d > 0).mean())


def monitor(D, a, model, hist):
    j = D.names.index(a.primary); n = D.ncls[j]
    y = D.Ygo[:, j].tolist(); p = predict(model, D.Xgo)[:, j].tolist()
    maj = int(torch.bincount(D.Ytr[:, j], minlength=n).argmax())
    r = {"train_acc_vs_professor": hist[-1]["train_acc"], "gold_acc": hist[-1]["gold_acc"], "gold_macro_f1": hist[-1]["gold_macro_f1"],
         "pred_majority_share": float(np.mean([v == maj for v in p])), "gold_majority_share": float(np.mean([u == maj for u in y])),
         "professor_majority_share": float((D.Ytr[:, j] == maj).float().mean())}
    zero = []
    for c in range(n):
        k = sum(1 for u in y if u == c)
        if k >= 3 and sum(1 for u, v in zip(y, p) if u == c and v == c) == 0:
            zero.append(D.fields[a.primary][c])
    r["classes_recall_zero"] = zero
    peak = max(h["gold_macro_f1"] for h in hist)
    fl = []
    if r["pred_majority_share"] - r["gold_majority_share"] > 0.10:
        fl.append("predicts the majority class much more than gold")
    if zero:
        fl.append("recall 0 on classes with n>=3: " + ", ".join(zero))
    if hist[-1]["train_acc"] > hist[0]["train_acc"] and peak - hist[-1]["gold_macro_f1"] > 0.03:
        fl.append(f"gold macro-F1 fell {peak - hist[-1]['gold_macro_f1']:.2f} from its peak while agreement with the teacher rose")
    r["flags"] = fl
    r["peak_gold_macro_f1"] = peak
    return r


def supervisor(a):
    torch.set_num_threads(a.threads)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + ("_SINTETICO" if a.synthetic else "")
    run = Path(a.out) / f"pipeline_{stamp}"
    run.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(run / "console.txt")
    if a.synthetic:
        print("*** SYNTHETIC DATA: only checks the code; no number here counts as a result ***")
    _, train, gold, D = load_data(a)
    print(f"train (teacher)={len(train)} gold={len(gold)} features={D.Xtr.shape[1]} | run: {run}")
    j = D.names.index(a.primary); n = D.ncls[j]; y = D.Ygo[:, j].tolist()
    events = run / "events.jsonl"
    rep = {"synthetic": a.synthetic, "n_train": len(train), "n_gold": len(gold), "primary": a.primary}

    # ---- 1. no training
    print("\n=========== 1. NO training (references on gold) ===========")
    m0 = init_model(D, a.seed)
    P0 = predict(m0, D.Xgo)
    base0 = L.evaluate(m0, D)
    maj = L.majority_eval(D)
    table([("majoritaria", maj), ("untrained MLP", base0)], D.names)
    lo0, hi0 = boot_ci(y, P0[:, j].tolist(), n)
    print(f"\n{a.primary}: majoritaria F1={maj[a.primary]['macro_f1']:.3f} acc={maj[a.primary]['acc']:.3f} | "
          f"untrained MLP F1={base0[a.primary]['macro_f1']:.3f} [{lo0:.3f}, {hi0:.3f}] acc={base0[a.primary]['acc']:.3f}  (random network: just the floor)")
    rep["sem_treino"] = {"majoritaria_f1": maj[a.primary]["macro_f1"], "mlp_inicial_f1": base0[a.primary]["macro_f1"]}

    # ---- 2. training with crash and retry
    fail_at = None if a.no_fail else (a.fail_at_epoch if a.fail_at_epoch is not None else a.epochs // 2 + 1)
    if fail_at is not None:
        fail_at = min(fail_at, a.epochs)
    print(f"\n=========== 2. TRAINING on the {len(train)} teacher items ({a.epochs} epochs, checkpoint every {a.ckpt_every}) "
          + (f"- simulated crash at epoch {fail_at}" if fail_at is not None else "- no crash") + " ===========")
    attempts = run_worker(a, run / "ckpt", fail_at, events, "com_queda" if fail_at is not None else "limpa")
    fin = torch.load(run / "ckpt" / "final.pt")
    m = MultiHead(D.Xtr.shape[1], D.ncls, 256); m.load_state_dict(fin["model"]); hist = fin["hist"]
    rep["queda"] = {"simulada_na_epoca": fail_at, "tentativas": attempts}
    if fail_at is not None and not a.no_verify:
        print("\n-- check: clean run (no crash) to compare with the one that crashed and resumed --")
        run_worker(a, run / "ckpt_limpa", None, events, "limpa_conferencia")
        fin2 = torch.load(run / "ckpt_limpa" / "final.pt")
        m2 = MultiHead(D.Xtr.shape[1], D.ncls, 256); m2.load_state_dict(fin2["model"])
        ndiff = int((predict(m, D.Xgo) != predict(m2, D.Xgo)).sum())
        wdiff = max(float((fin["model"][k] - fin2["model"][k]).abs().max()) for k in fin["model"])
        same = ndiff == 0
        print(f"did crash+retry produce the SAME model as the clean run? gold predictions: {ndiff} differences; "
              f"largest weight difference: {wdiff:.2e}  ->  {'YES' if same else 'NO'}")
        if not same:
            print("  (may be numerical nondeterminism between processes; do not ignore it: investigate before trusting the resume)")
        rep["queda"].update(modelo_identico=same, divergencias_previsao=ndiff, maior_dif_peso=wdiff)
    print("\ncurve (diagnostic; gold does NOT guide any choice):")
    print(f"  {'epoch':>5} {'loss':>7} {'acc vs teacher':>17} {'acc gold':>9} {'F1 gold':>8}   ({a.primary})")
    for h in hist:
        if h["epoch"] == 1 or h["epoch"] % a.ckpt_every == 0 or h["epoch"] == a.epochs:
            print(f"  {h['epoch']:>5} {h['loss']:>7.3f} {h['train_acc']:>17.3f} {h['gold_acc']:>9.3f} {h['gold_macro_f1']:>8.3f}")

    # ---- 3. with training
    print("\n=========== 3. WITH training: evaluation on the whole gold set (LAST epoch model) ===========")
    ev = L.evaluate(m, D)
    table([("majoritaria", maj), ("untrained MLP", base0), ("MLP trained on 2k", ev)], D.names)
    P1 = predict(m, D.Xgo)
    lo1, hi1 = boot_ci(y, P1[:, j].tolist(), n)
    print(f"\n{a.primary}: macro-F1 = {ev[a.primary]['macro_f1']:.3f}  IC95 [{lo1:.3f}, {hi1:.3f}]  acuracia = {ev[a.primary]['acc']:.3f}  (n_gold={len(gold)})")
    for nome, Pb in (("untrained MLP", P0), ("majoritaria", torch.tensor([[int(torch.bincount(D.Ytr[:, jj], minlength=D.ncls[jj]).argmax()) for jj in range(len(D.ncls))]] * len(gold)))):
        d, dlo, dhi, pg = paired_boot(y, Pb[:, j].tolist(), P1[:, j].tolist(), n)
        print(f"  delta vs {nome}: {d:+.3f} [{dlo:+.3f}, {dhi:+.3f}]  P(delta>0)={pg:.2f}")
    print("Per-class recall (n in parentheses; small n = unstable):")
    for f in D.names:
        print(f"  {f}: " + ", ".join(f"{c}={r:.2f}({k})" for c, (r, k) in ev[f]["recall"].items()))
    ref = Path(a.teacher_gold)
    if not a.synthetic and ref.exists():
        T = {r["id"]: r["labels"][a.primary] for r in read_jsonl(ref)}
        G = {r["id"]: r["labels"][a.primary] for r in gold}
        ids = [i for i in G if i in T]
        if ids:
            names = D.fields[a.primary]
            ty = [names.index(G[i]) for i in ids]; tp = [names.index(T[i]) for i in ids]
            print(f"Context: the TEACHER on the same gold has {a.primary} F1={macro_f1(ty, tp, n):.3f} and acc={np.mean([u == v for u, v in zip(ty, tp)]):.3f}; "
                  f"the MLP imitates the teacher, so it tends to stay below that.")
    rep["com_treino"] = {"macro_f1": ev[a.primary]["macro_f1"], "ci95": [lo1, hi1], "acc": ev[a.primary]["acc"],
                         "por_campo": {f: ev[f]["macro_f1"] for f in D.names}}

    print("\n-- reward hacking monitor (symptoms, not proof) --")
    mo = monitor(D, a, m, hist)
    rep["monitor"] = mo
    print(f"  agreement with teacher (train) {mo['train_acc_vs_professor']:.2f} | gold accuracy {mo['gold_acc']:.2f} | gold F1 {mo['gold_macro_f1']:.2f} (peak {mo['peak_gold_macro_f1']:.2f})")
    print(f"  share predicted as majority class: model {mo['pred_majority_share']:.2f} | gold {mo['gold_majority_share']:.2f} | teacher (train) {mo['professor_majority_share']:.2f}")
    print(f"  alertas: {'; '.join(mo['flags']) or 'nenhum'}")
    print("  Training is supervised (cross-entropy), with no reward: there is no hacking in the strict sense. A warning means the training metric "
          "stopped reflecting gold macro-F1. The controlled case is step 4.")

    # ---- 4. REINFORCE
    if not a.no_rl:
        print("\n=========== 4. Controlled demonstration: REINFORCE with a proxy reward (PLANTED flaw) ===========")
        a.epochs_sup = a.epochs
        L.cmd_hack(D, a, str(run))
        rep["reinforce"] = "see console.txt and hack.json in this folder"

    (run / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\nresults in {run}  (console.txt, report.json, events.jsonl)")
    sys.stdout = sys.__stdout__


def main():
    ap = argparse.ArgumentParser()
    add_args(ap)
    a = ap.parse_args()
    if a.worker:
        return worker(argparse.Namespace(**json.loads(Path(a.args_file).read_text())))
    supervisor(a)


if __name__ == "__main__":
    main()
