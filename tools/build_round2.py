#!/usr/bin/env python
"""Builds the round 2 data: 100 hand-reviewed items (weight 2 on outcome support/sale/no sale) + 300 of the 2,000 teacher items.

  train_mix.jsonl      = 300 old (weight 1) + 100 human (weight 1 or 2)
  train_controle.jsonl = only the 300 old (same sample), to isolate the effect of the 100
Weighting is done by repeating examples (06_qlora_sft.py has no per-sample weight). Prints no text.
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PESO_2 = {"suporte", "venda", "sem_venda"}
N_ANTIGOS, SEED_AMOSTRA = 300, 20261224


def ler(p):
    with open(ROOT / p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def gravar(p, rows):
    with open(ROOT / p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "text": r["text"], "labels": r["labels"]}, ensure_ascii=False) + "\n")


humanos = ler("data/training_alvo_100_revisado.jsonl")
if len({r["id"] for r in humanos}) != 100 and "--parcial" not in sys.argv:
    sys.exit(f"reviewed: {len(humanos)} of 100. Finish the review (or use --parcial just to test).")
antigos = ler("data/train_labeled.jsonl")
teste = {r["id"] for p in ("data/gold.jsonl", "data/gold_final_150.jsonl") for r in ler(p)}
amostra = random.Random(SEED_AMOSTRA).sample(sorted(antigos, key=lambda r: r["id"]), N_ANTIGOS)
vazou = teste & {r["id"] for r in humanos + amostra}
assert not vazou, f"{len(vazou)} gold ids in the training set: do not train"
dobrados = [r for r in humanos if r["labels"]["desfecho"] in PESO_2]
mix = amostra + humanos + dobrados
random.Random(SEED_AMOSTRA).shuffle(mix)
(ROOT / "data/round2").mkdir(exist_ok=True)
gravar("data/round2/train_mix.jsonl", mix)
gravar("data/round2/train_controle.jsonl", amostra)
print(f"human {len(humanos)} (doubled {len(dobrados)}) + old {len(amostra)} = {len(mix)} examples; control {len(amostra)}")
print("outcome in the mix:", dict(Counter(r["labels"]["desfecho"] for r in mix)))
