#!/usr/bin/env python
"""Cheap CPU baseline: multilingual embeddings + MLP (one hidden layer) in PyTorch.

Step 1: trains on the teacher labels (noisy), evaluates on gold.
Step 2 (fine-tuning): adjusts with human gold labels in 5-fold CV, comparing
         training from scratch vs freezing the 1st layer vs full fine-tuning with low/high LR.
Everything reports macro-F1 and accuracy on the main field. It is the floor to compare with the LLM.

Usage: python src/05_mlp_baseline.py
"""
import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from common import accuracy, load_config, macro_f1, read_jsonl


class MLP(nn.Module):
    def __init__(self, d_in, d_hidden, n_classes):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(0.2)
        self.fc2 = nn.Linear(d_hidden, n_classes)

    def forward(self, x):
        return self.fc2(self.drop(self.act(self.fc1(x))))


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def fit(model, X, y, epochs, lr, params=None, bs=64, wd=1e-4):
    opt = torch.optim.AdamW(params if params is not None else model.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.CrossEntropyLoss()
    n = X.shape[0]
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            lossf(model(X[idx]), y[idx]).backward()
            opt.step()
    return model


@torch.no_grad()
def predict(model, X):
    model.eval()
    return model(X).argmax(1).tolist()


def embed(texts, name, cache):
    cache = Path(cache)
    if cache.exists():
        arr = np.load(cache)
        if arr.shape[0] == len(texts):
            return arr
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(name)
    arr = m.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, arr)
    return arr


def report(name, y_true, y_pred, classes):
    yt = [classes[i] for i in y_true]
    yp = [classes[i] for i in y_pred]
    r = {"macro_f1": round(macro_f1(yt, yp, classes), 4), "accuracy": round(accuracy(yt, yp), 4)}
    print(f"{name:<22} macro-F1={r['macro_f1']:.3f}  acc={r['accuracy']:.3f}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--embed-model", default="paraphrase-multilingual-MiniLM-L12-v2")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    cfg = load_config(args.config)
    field = cfg["task"]["primary_field"]
    classes = cfg["task"]["fields"][field]
    c2i = {c: i for i, c in enumerate(classes)}
    d = Path(cfg["data"]["dir"])

    train = [r for r in read_jsonl(d / "train_labeled.jsonl") if r["labels"][field] in c2i]
    gold = [r for r in read_jsonl(d / "gold.jsonl") if r["labels"][field] in c2i]
    Xtr = torch.tensor(embed([r["text"] for r in train], args.embed_model, d / "emb_train.npy"), dtype=torch.float32)
    Xg = torch.tensor(embed([r["text"] for r in gold], args.embed_model, d / "emb_gold.npy"), dtype=torch.float32)
    ytr = torch.tensor([c2i[r["labels"][field]] for r in train])
    yg = torch.tensor([c2i[r["labels"][field]] for r in gold])
    print(f"train (teacher): {len(train)}  gold: {len(gold)}  classes: {classes}")

    results = {}
    seed_all(args.seed)
    pre = MLP(Xtr.shape[1], args.hidden, len(classes))
    fit(pre, Xtr, ytr, args.epochs, 1e-3)
    results["pretrained_teacher_labels"] = report("pretrained (teacher)", yg.tolist(), predict(pre, Xg), classes)

    # 5-fold on gold: each mode trains on 4/5 of the human labels and is tested on 1/5
    rng = np.random.RandomState(args.seed)
    order = rng.permutation(len(gold))
    folds = np.array_split(order, args.folds)
    modes = {
        "scratch_gold": lambda: (MLP(Xtr.shape[1], args.hidden, len(classes)), None, 1e-3),
        "ft_head_only": lambda: _freeze_first(copy.deepcopy(pre)),
        "ft_full_lowlr": lambda: (copy.deepcopy(pre), None, 1e-4),
        "ft_full_highlr": lambda: (copy.deepcopy(pre), None, 1e-3),
    }
    for name, make in modes.items():
        preds = np.zeros(len(gold), dtype=int)
        for k in range(args.folds):
            te = folds[k]
            tr = np.concatenate([folds[j] for j in range(args.folds) if j != k])
            seed_all(args.seed + k)
            model, params, lr = make()
            fit(model, Xg[tr], yg[tr], args.epochs, lr, params=params)
            preds[te] = predict(model, Xg[te])
        results[name] = report(name, yg.tolist(), preds.tolist(), classes)

    Path("results").mkdir(exist_ok=True)
    Path("results/mlp_baseline.json").write_text(json.dumps(results, indent=2))
    print("saved to results/mlp_baseline.json")


def _freeze_first(model):
    for p in model.fc1.parameters():
        p.requires_grad = False
    return model, list(model.fc2.parameters()), 1e-3


if __name__ == "__main__":
    main()
