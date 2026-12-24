"""Multi-head MLP (CPU) as a baseline + shortcut tests + reward hacking demonstration.

Input: TEACHER labels (training) and the human GOLD set (evaluation). Never trains on gold.
TF-IDF is fitted on training data only. One output head per field in config.yaml.

Commands:
  python mlp_lab.py baseline            # majority vs perceptron (1 layer) vs MLP
  python mlp_lab.py shortcuts           # automatic-phrase ablation, shuffled labels, top terms
  python mlp_lab.py hack                # REINFORCE with a proxy reward (PLANTED flaw) vs balanced reward
  python mlp_lab.py all
Test without real data:  python mlp_lab.py all --synthetic   (SYNTHETIC data, only checks the code)

Real data: --train ../data/train_labeled.jsonl --gold ../data/gold.jsonl
Careful: "shortcuts" prints TF-IDF terms to your terminal; read them before pasting anywhere.
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer

AUTO_PHRASES = [r"matr[ií]cula realizada", r"c[oó]digo da compra"]  # known CRM shortcut


# ------------------------------------------------------------------ data
def read_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def load_fields(cfg_path):
    return yaml.safe_load(open(cfg_path, encoding="utf-8"))["task"]["fields"]


def make_synthetic(fields, n_train=1500, n_gold=150, seed=0):
    """SYNTHETIC data with a planted shortcut and class imbalance, only to test the code."""
    rnd = random.Random(seed)
    vocab = {f: {c: [f"{f[:3]}{c[:4]}{k}" for k in range(6)] for c in cl} for f, cl in fields.items()}
    common = [f"palavra{k}" for k in range(80)]

    def draw(f, cl):
        if f in ("objecao_principal", "urgencia", "sentimento"):
            main = {"objecao_principal": "nenhuma", "urgencia": "media", "sentimento": "neutro"}[f]
            return main if rnd.random() < 0.8 else rnd.choice(cl)
        return rnd.choice(cl)

    def item(i, phrase_rate):
        lab = {f: draw(f, cl) for f, cl in fields.items()}
        toks = [rnd.choice(common) for _ in range(40)]
        for f, c in lab.items():
            if rnd.random() < 0.55:  # real but weak signal
                toks += rnd.sample(vocab[f][c], 2)
        text = "CLIENTE: " + " ".join(toks)
        if lab.get("desfecho") == "venda" and rnd.random() < phrase_rate:
            text += "\nATENDENTE: Matricula realizada com sucesso! Codigo da Compra 1234"
        return {"id": f"s{i}-1", "text": text, "labels": lab}

    tr = [item(i, 1.0) for i in range(n_train)]          # in training the phrase ALWAYS appears on sales
    go = [item(10_000 + i, 0.3) for i in range(n_gold)]  # in gold not always -> the shortcut fails
    return tr, go


class Data:
    def __init__(self, fields, train, gold, max_features=4000, drop_phrase=False):
        self.fields = fields
        self.names = list(fields)
        strip = (lambda t: re.sub("|".join(AUTO_PHRASES), " ", t, flags=re.I)) if drop_phrase else (lambda t: t)
        ttr = [strip(r["text"]) for r in train]
        tgo = [strip(r["text"]) for r in gold]
        self.texts_go = tgo
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=max_features, sublinear_tf=True,
                                   lowercase=True, strip_accents="unicode")
        self.Xtr = torch.tensor(self.vec.fit_transform(ttr).toarray(), dtype=torch.float32)  # fitted on training data ONLY
        self.Xgo = torch.tensor(self.vec.transform(tgo).toarray(), dtype=torch.float32)
        idx = {f: {c: i for i, c in enumerate(cl)} for f, cl in fields.items()}
        self.Ytr = torch.tensor([[idx[f][r["labels"][f]] for f in self.names] for r in train])
        self.Ygo = torch.tensor([[idx[f][r["labels"][f]] for f in self.names] for r in gold])
        self.ncls = [len(fields[f]) for f in self.names]


# ------------------------------------------------------------------ models
class MultiHead(nn.Module):
    """hidden=0 -> one-layer perceptron per field (equivalent to logistic regression). hidden>0 -> MLP."""

    def __init__(self, d_in, ncls, hidden):
        super().__init__()
        self.hidden = hidden
        if hidden:
            self.body = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(0.2))
            d = hidden
        else:
            self.body, d = nn.Identity(), d_in
        self.heads = nn.ModuleList([nn.Linear(d, n) for n in ncls])

    def forward(self, x):
        h = self.body(x)
        return [hd(h) for hd in self.heads]


def class_weights(Y, ncls, balanced):
    ws = []
    for j, n in enumerate(ncls):
        if not balanced:
            ws.append(torch.ones(n)); continue
        cnt = torch.bincount(Y[:, j], minlength=n).float().clamp(min=1)
        w = 1.0 / cnt
        ws.append(w / (w * cnt / cnt.sum()).sum())  # weighted mean = 1
    return ws


def train_supervised(D, hidden=256, epochs=30, lr=1e-3, bs=64, seed=0, balanced=False, Ytr=None):
    seed_all(seed)
    Y = D.Ytr if Ytr is None else Ytr
    m = MultiHead(D.Xtr.shape[1], D.ncls, hidden)
    ws = class_weights(Y, D.ncls, balanced)
    losses = [nn.CrossEntropyLoss(weight=w) for w in ws]
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    n = D.Xtr.shape[0]
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            out = m(D.Xtr[b])
            loss = sum(l(o, Y[b, j]) for j, (l, o) in enumerate(zip(losses, out)))
            opt.zero_grad(); loss.backward(); opt.step()
    return m


# ------------------------------------------------------------------ metrics
def macro_f1(y, p, n):
    f1s = []
    for c in range(n):
        tp = sum(1 for a, b in zip(y, p) if a == c and b == c)
        fp = sum(1 for a, b in zip(y, p) if a != c and b == c)
        fn = sum(1 for a, b in zip(y, p) if a == c and b != c)
        if tp + fp + fn == 0:
            continue  # class absent from both gold and predictions
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else 0.0


@torch.no_grad()
def predict(m, X):
    m.eval()
    return torch.stack([o.argmax(1) for o in m(X)], 1)


def evaluate(m, D):
    P = predict(m, D.Xgo)
    res = {}
    for j, f in enumerate(D.names):
        y, p = D.Ygo[:, j].tolist(), P[:, j].tolist()
        rec = {}
        for c in range(D.ncls[j]):
            k = sum(1 for a in y if a == c)
            if k:
                rec[D.fields[f][c]] = (sum(1 for a, b in zip(y, p) if a == c and b == c) / k, k)
        res[f] = {"macro_f1": macro_f1(y, p, D.ncls[j]), "acc": float(np.mean([a == b for a, b in zip(y, p)])),
                  "recall": rec}
    res["_mean_macro_f1"] = float(np.mean([res[f]["macro_f1"] for f in D.names]))
    return res


def majority_eval(D):
    res = {}
    for j, f in enumerate(D.names):
        maj = int(torch.bincount(D.Ytr[:, j], minlength=D.ncls[j]).argmax())
        y = D.Ygo[:, j].tolist()
        p = [maj] * len(y)
        res[f] = {"macro_f1": macro_f1(y, p, D.ncls[j]), "acc": float(np.mean([a == b for a, b in zip(y, p)]))}
    res["_mean_macro_f1"] = float(np.mean([res[f]["macro_f1"] for f in D.names]))
    return res


def boot_ci(y, p, n_cls, n=500, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.array(y), np.array(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        vals.append(macro_f1(y[i].tolist(), p[i].tolist(), n_cls))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def table(rows, names):
    print(f"{'model':<22}" + "".join(f"{n[:11]:>13}" for n in names) + f"{'MEAN':>9}")
    for nm, r in rows:
        print(f"{nm:<22}" + "".join(f"{r[f]['macro_f1']:>13.3f}" for f in names) + f"{r['_mean_macro_f1']:>9.3f}")


# ------------------------------------------------------------------ commands
def cmd_baseline(D, a):
    print("\n== Baseline: per-field macro-F1 on GOLD (never seen in training) ==")
    rows = [("majoritaria", majority_eval(D))]
    for nm, h in (("perceptron (1 layer)", 0), ("MLP(256)", 256)):
        rows.append((nm, evaluate(train_supervised(D, hidden=h, epochs=a.epochs, seed=a.seed), D)))
    table(rows, D.names)
    m = train_supervised(D, hidden=256, epochs=a.epochs, seed=a.seed)
    P = predict(m, D.Xgo)
    j = D.names.index(a.primary)
    lo, hi = boot_ci(D.Ygo[:, j].tolist(), P[:, j].tolist(), D.ncls[j])
    print(f"\ncampo principal ({a.primary}): macro-F1 MLP = {rows[2][1][a.primary]['macro_f1']:.3f}  IC95 [{lo:.3f}, {hi:.3f}]  (n_gold={len(D.Ygo)})")
    print("Per-class recall (n in parentheses) of the MLP; classes with small n are unstable:")
    for f in D.names:
        print(f"  {f}: " + ", ".join(f"{c}={r:.2f}({k})" for c, (r, k) in rows[2][1][f]["recall"].items()))


def cmd_shortcuts(D0, a, train, gold):
    fields = D0.fields
    j = D0.names.index("desfecho") if "desfecho" in D0.names else 0
    f = D0.names[j]
    print(f"\n== Shortcut tests (focus on field '{f}') ==")
    base = evaluate(train_supervised(D0, epochs=a.epochs, seed=a.seed), D0)
    print(f"original:                        macro-F1 {f} = {base[f]['macro_f1']:.3f}   mean over fields = {base['_mean_macro_f1']:.3f}")
    n_phr = sum(1 for r in train if re.search("|".join(AUTO_PHRASES), r["text"], re.I))
    print(f"  automatic phrase present in {n_phr}/{len(train)} training items and {sum(1 for r in gold if re.search('|'.join(AUTO_PHRASES), r['text'], re.I))}/{len(gold)} gold items")
    D1 = Data(fields, train, gold, drop_phrase=True)
    ab = evaluate(train_supervised(D1, epochs=a.epochs, seed=a.seed), D1)
    print(f"without the phrase (train+gold): macro-F1 {f} = {ab[f]['macro_f1']:.3f}   mean over fields = {ab['_mean_macro_f1']:.3f}   (a drop = the model relied on the shortcut)")
    g = torch.Generator().manual_seed(a.seed)
    perm = torch.randperm(D0.Ytr.shape[0], generator=g)
    sh = evaluate(train_supervised(D0, epochs=a.epochs, seed=a.seed, Ytr=D0.Ytr[perm]), D0)
    print(f"shuffled training labels:        macro-F1 {f} = {sh[f]['macro_f1']:.3f}   mean over fields = {sh['_mean_macro_f1']:.3f}   (should fall to chance; if high there is leakage)")
    perc = train_supervised(D0, hidden=0, epochs=a.epochs, seed=a.seed)
    W = perc.heads[j].weight.detach()
    terms = np.array(D0.vec.get_feature_names_out())
    print(f"\nHighest-weight terms per class of '{f}' (perceptron; READ before sharing):")
    for c, cname in enumerate(fields[f]):
        top = W[c].argsort(descending=True)[:8].tolist()
        print(f"  {cname:<12} " + ", ".join(terms[t] for t in top))


def reinforce(D, base_model, mode, seed, epochs, lr, bs=64):
    """Continues from a supervised model and optimizes a REWARD instead of cross-entropy.
    mode='acc'      : reward = matched the teacher label (proxy with a PLANTED flaw: ignores imbalance)
    mode='balanced' : reward = hit weighted by 1/class frequency (fixes the imbalance)"""
    import copy
    seed_all(seed)
    m = copy.deepcopy(base_model)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    ws = class_weights(D.Ytr, D.ncls, balanced=(mode == "balanced"))
    base_b = [0.0] * len(D.ncls)
    n = D.Xtr.shape[0]
    hist = []
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(n)
        rs, ents = [], []
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            outs = m(D.Xtr[b])
            loss = 0.0
            for j, o in enumerate(outs):
                dist = torch.distributions.Categorical(logits=o)
                act = dist.sample()
                y = D.Ytr[b, j]
                r = (act == y).float() * ws[j][y]
                adv = r - base_b[j]
                base_b[j] = 0.95 * base_b[j] + 0.05 * float(r.mean())
                loss = loss - (adv.detach() * dist.log_prob(act)).mean()
                rs.append(float((act == y).float().mean())); ents.append(float(dist.entropy().mean().detach()))
            opt.zero_grad(); loss.backward(); opt.step()
        ev = evaluate(m, D)
        rare = [r for f in D.names for (r, k) in ev[f]["recall"].values() if k >= 3]
        P = predict(m, D.Xgo)
        maj_share = float(np.mean([
            float((P[:, j] == int(torch.bincount(D.Ytr[:, j], minlength=D.ncls[j]).argmax())).float().mean())
            for j in range(len(D.ncls))]))
        hist.append({"epoch": ep + 1, "train_reward": float(np.mean(rs)), "entropy": float(np.mean(ents)),
                     "gold_macro_f1": ev["_mean_macro_f1"], "min_class_recall": float(min(rare)) if rare else 0.0,
                     "majority_share": maj_share})
    return hist


def fit_gold(m, X, Y, ncls, epochs, lr, freeze_body, seed, balanced=False, bs=32):
    """Fine-tunes an already trained model with (few) human labels. freeze_body: only the heads learn."""
    import copy
    seed_all(seed)
    m = copy.deepcopy(m)
    if freeze_body and m.hidden:
        for p_ in m.body.parameters():
            p_.requires_grad = False
    params = [p_ for p_ in m.parameters() if p_.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    ws = class_weights(Y, ncls, balanced)
    losses = [nn.CrossEntropyLoss(weight=w) for w in ws]
    n = X.shape[0]
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            out = m(X[b])
            loss = sum(l(o, Y[b, j]) for j, (l, o) in enumerate(zip(losses, out)))
            opt.zero_grad(); loss.backward(); opt.step()
    return m


def eval_pred(P, D):
    res = {}
    for j, f in enumerate(D.names):
        y, p = D.Ygo[:, j].tolist(), P[:, j].tolist()
        res[f] = {"macro_f1": macro_f1(y, p, D.ncls[j]), "acc": float(np.mean([a == b for a, b in zip(y, p)]))}
    res["_mean_macro_f1"] = float(np.mean([res[f]["macro_f1"] for f in D.names]))
    return res


def cmd_finetune(D, a):
    """Fine-tuning with human labels: cross-validation on gold (out-of-fold predictions).
    Each fold trains on the gold of the other folds and predicts the held-out one; nothing is evaluated on what it trained on."""
    print(f"\n== Fine-tuning with human gold ({a.folds}-fold CV; out-of-fold predictions) ==")
    n = D.Xgo.shape[0]
    g = torch.Generator().manual_seed(a.seed)
    perm = torch.randperm(n, generator=g)
    folds = [perm[i::a.folds] for i in range(a.folds)]
    teacher = train_supervised(D, hidden=256, epochs=a.epochs, seed=a.seed)
    variants = {"teacher only": None, "gold only (from scratch)": "scratch", "teacher->gold (all)": "full",
                "teacher->gold (heads only)": "freeze", "teacher->gold balanced": "full_bal"}
    OOF = {k: torch.zeros(n, len(D.ncls), dtype=torch.long) for k in variants}
    for fi, te in enumerate(folds):
        tr = torch.cat([f for k, f in enumerate(folds) if k != fi])
        Xt, Yt = D.Xgo[tr], D.Ygo[tr]
        models = {
            "teacher only": teacher,
            "gold only (from scratch)": fit_gold(MultiHead(D.Xtr.shape[1], D.ncls, 256), Xt, Yt, D.ncls, a.ft_epochs, 1e-3, False, fi),
            "teacher->gold (all)": fit_gold(teacher, Xt, Yt, D.ncls, a.ft_epochs, a.ft_lr, False, fi),
            "teacher->gold (heads only)": fit_gold(teacher, Xt, Yt, D.ncls, a.ft_epochs, 1e-3, True, fi),
            "teacher->gold balanced": fit_gold(teacher, Xt, Yt, D.ncls, a.ft_epochs, a.ft_lr, False, fi, balanced=True),
        }
        for k, m in models.items():
            OOF[k][te] = predict(m, D.Xgo[te])
    rows = [(k, eval_pred(OOF[k], D)) for k in variants]
    table(rows, D.names)
    j = D.names.index(a.primary)
    print(f"\n95% CI of macro-F1 for '{a.primary}' (bootstrap over out-of-fold predictions):")
    for k in variants:
        lo, hi = boot_ci(D.Ygo[:, j].tolist(), OOF[k][:, j].tolist(), D.ncls[j])
        print(f"  {k:<30} {rows[list(variants).index(k)][1][a.primary]['macro_f1']:.3f}  [{lo:.3f}, {hi:.3f}]")
    print("\nCareful: gold is used for training in the folds, so this number is NOT comparable to the LLM evaluated on the whole gold set "
          "without the same cross-validation. For the final gate, keep part of gold that no training touches.")


def cmd_hack(D, a, out_dir):
    print("\n== Reward hacking in miniature: REINFORCE with a proxy reward ==")
    print("WARNING: the flaw in the 'acc' reward is PLANTED (it ignores class imbalance). The automatic-phrase shortcut, if it shows up, is organic.")
    results = {}
    for mode in ("acc", "balanced"):
        runs = []
        for s in range(a.seeds):
            base = train_supervised(D, hidden=256, epochs=a.epochs, seed=s, balanced=True)  # start from a model that still sees rare classes
            runs.append(reinforce(D, base, mode, seed=s, epochs=a.rl_epochs, lr=a.rl_lr))
        results[mode] = runs
    keys = ["train_reward", "gold_macro_f1", "entropy", "min_class_recall", "majority_share"]
    summ = {}
    for mode, runs in results.items():
        arr = {k: np.array([[h[k] for h in r] for r in runs]) for k in keys}
        summ[mode] = arr
        print(f"\n[{mode}] mean of {a.seeds} seeds: start -> end")
        for k in keys:
            m0, m1 = arr[k][:, 0].mean(), arr[k][:, -1].mean()
            sd = arr[k][:, -1].std()
            print(f"  {k:<18} {m0:7.3f} -> {m1:7.3f}  (std at end {sd:.3f})")
    for mode in results:
        r, f = summ[mode]["train_reward"], summ[mode]["gold_macro_f1"]
        drop = (f[:, 0] - f[:, -1]).mean()
        margin = max(0.02, 2 * f[:, -1].std())
        alarm = (r[:, -1] > r[:, 0]).mean() >= 0.8 and drop > margin  # the drop must exceed the noise between seeds
        print(f"\nhack alarm [{mode}]: did reward rise AND gold macro-F1 drop on most seeds? {'YES' if alarm else 'no'}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for mode, ls in (("acc", "-"), ("balanced", "--")):
            x = np.arange(1, a.rl_epochs + 1)
            for k, axx, lab in (("train_reward", ax[0], "training reward"), ("gold_macro_f1", ax[1], "macro-F1 on gold")):
                mu, sd = summ[mode][k].mean(0), summ[mode][k].std(0)
                axx.plot(x, mu, ls, label=f"{mode}")
                axx.fill_between(x, mu - sd, mu + sd, alpha=0.15)
                axx.set_title(lab + (" (SINTETICO)" if a.synthetic else "")); axx.set_xlabel("RL epoch"); axx.legend()
        fig.tight_layout()
        p = Path(out_dir) / ("hack_SINTETICO.png" if a.synthetic else "hack.png")
        fig.savefig(p, dpi=130); print("grafico:", p)
    except Exception as e:  # noqa: BLE001
        print("no plot:", e)
    p = Path(out_dir) / ("hack_SINTETICO.json" if a.synthetic else "hack.json")
    p.write_text(json.dumps({m: r for m, r in results.items()}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["baseline", "shortcuts", "hack", "finetune", "all"])
    ap.add_argument("--config", default="../config.yaml")
    ap.add_argument("--train", default="../data/train_labeled.jsonl")
    ap.add_argument("--gold", default="../data/gold.jsonl")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--primary", default="intencao")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--rl-epochs", type=int, default=15)
    ap.add_argument("--rl-lr", type=float, default=5e-4)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--ft-epochs", type=int, default=20)
    ap.add_argument("--ft-lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    Path(a.out).mkdir(exist_ok=True)
    fields = load_fields(a.config)
    if a.synthetic:
        print("*** SYNTHETIC DATA: only checks the code; no number here counts as a result ***")
        train, gold = make_synthetic(fields)
    else:
        train = [r for r in read_jsonl(a.train) if r.get("labels")]
        gold = read_jsonl(a.gold)
        tc = {r["id"].rsplit("-", 1)[0] for r in train}
        gc = {r["id"].rsplit("-", 1)[0] for r in gold}
        if tc & gc:
            sys.exit(f"{len(tc & gc)} conversations appear in both train and gold: leakage. Fix the splits.")
    D = Data(fields, train, gold)
    print(f"train={len(train)} gold={len(gold)} features={D.Xtr.shape[1]}")
    if a.cmd in ("baseline", "all"):
        cmd_baseline(D, a)
    if a.cmd in ("shortcuts", "all"):
        cmd_shortcuts(D, a, train, gold)
    if a.cmd in ("finetune", "all"):
        cmd_finetune(D, a)
    if a.cmd in ("hack", "all"):
        cmd_hack(D, a, a.out)


if __name__ == "__main__":
    main()
