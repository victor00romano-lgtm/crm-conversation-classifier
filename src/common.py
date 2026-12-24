"""Shared functions: config, prompt, strict JSON parsing and metrics."""
import json
import random
import re
from collections import Counter
from pathlib import Path

import yaml


def load_config(path="config.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------- prompt
def system_prompt(cfg):
    t = cfg["task"]
    fields = t["fields"]
    lines = [t["system_instruction"].strip(), "", "Campos e valores permitidos:"]
    for k, v in fields.items():
        lines.append(f"- {k}: " + " | ".join(map(str, v)))
    example = {k: v[0] for k, v in fields.items()}
    lines += ["", "Exemplo do formato exato: " + json.dumps(example, ensure_ascii=False)]
    return "\n".join(lines)


def build_messages(cfg, text):
    return [
        {"role": "system", "content": system_prompt(cfg)},
        {"role": "user", "content": text},
    ]


def target_json(cfg, labels):
    return json.dumps({k: labels[k] for k in cfg["task"]["fields"]}, ensure_ascii=False)


def render_prompt(tok, cfg, text):
    """Prompt already rendered as text, identical in training and eval.
    enable_thinking=False is ignored by templates that do not use it."""
    return tok.apply_chat_template(
        build_messages(cfg, text),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


# ---------------------------------------------------------------- parsing
_THINK = re.compile(r"<think>.*?</think>", re.S)
_LOOSE = re.compile(r"\{.*?\}", re.S)


def _strip(s):
    s = _THINK.sub("", s).strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    return s


def strict_parse(s):
    """The whole answer must be a JSON object. Used in eval."""
    if s is None:
        return None
    try:
        d = json.loads(_strip(s))
        return d if isinstance(d, dict) else None
    except Exception:
        return None


def loose_parse(s):
    """Accepts JSON embedded in text. For diagnosis only."""
    if s is None:
        return None
    d = strict_parse(s)
    if d is not None:
        return d
    m = _LOOSE.search(_strip(s))
    if m:
        try:
            d = json.loads(m.group(0))
            return d if isinstance(d, dict) else None
        except Exception:
            return None
    return None


def clean_pred(d, cfg):
    """Maps dict -> {field: valid_value_or_None}."""
    if d is None:
        return None
    out = {}
    for k, allowed in cfg["task"]["fields"].items():
        v = d.get(k)
        if isinstance(v, str):
            v = v.strip().lower()
        out[k] = v if v in allowed else None
    return out


def is_fully_valid(pred):
    return pred is not None and all(v is not None for v in pred.values())


# ---------------------------------------------------------------- metrics
def macro_f1(y_true, y_pred, labels):
    f1s = []
    for c in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        if tp + fp + fn == 0:
            continue
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def accuracy(y_true, y_pred):
    return sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(1, len(y_true))


def bootstrap_ci(y_true, y_pred, fn, n=1000, seed=0, alpha=0.05):
    rng = random.Random(seed)
    m = len(y_true)
    vals = []
    for _ in range(n):
        idx = [rng.randrange(m) for _ in range(m)]
        vals.append(fn([y_true[i] for i in idx], [y_pred[i] for i in idx]))
    vals.sort()
    lo = vals[int(alpha / 2 * n)]
    hi = vals[max(0, int((1 - alpha / 2) * n) - 1)]
    return lo, hi


def class_distribution(rows, field):
    c = Counter(r["labels"][field] for r in rows if r.get("labels"))
    n = sum(c.values()) or 1
    return {k: {"n": v, "pct": round(100 * v / n, 1)} for k, v in c.most_common()}


def score_predictions(gold_rows, raw_outputs, cfg, n_boot=1000):
    """gold_rows: list with 'labels'. raw_outputs: raw model text, same order."""
    fields = cfg["task"]["fields"]
    primary = cfg["task"]["primary_field"]
    preds = [clean_pred(strict_parse(o), cfg) for o in raw_outputs]
    n = len(gold_rows)
    valid = [is_fully_valid(p) for p in preds]
    lenient = sum(1 for o in raw_outputs if loose_parse(o) is not None)
    res = {
        "n": n,
        "json_valid": sum(valid) / n,
        "json_valid_lenient": lenient / n,
        "fields": {},
    }
    exact = 0
    for g, p in zip(gold_rows, preds):
        if p and all(p[k] == g["labels"][k] for k in fields):
            exact += 1
    res["exact_match"] = exact / n
    for k, allowed in fields.items():
        yt = [g["labels"][k] for g in gold_rows]
        yp = [(p[k] if p and p[k] is not None else "__invalid__") for p in preds]
        mf = lambda a, b, allowed=allowed: macro_f1(a, b, allowed)
        entry = {
            "accuracy": accuracy(yt, yp),
            "macro_f1": mf(yt, yp),
        }
        if k == primary:
            entry["macro_f1_ci95"] = bootstrap_ci(yt, yp, mf, n=n_boot)
            entry["accuracy_ci95"] = bootstrap_ci(yt, yp, accuracy, n=n_boot)
        res["fields"][k] = entry
    res["primary"] = {"field": primary, **res["fields"][primary]}
    return res
