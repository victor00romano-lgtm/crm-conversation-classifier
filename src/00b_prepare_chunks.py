#!/usr/bin/env python
"""Turns data/bitrix_msgs.jsonl (one message per line, already ANONYMIZED by the CRM exporter, not included here) into conversation
chunks for the rest of the pipeline: data/anon.jsonl (input of 02_make_splits.py).

  python src/00b_prepare_chunks.py [--input data/bitrix_msgs.jsonl] [--tokenizer Qwen/Qwen3-8B]

What it does:
  1. builds the conversation text as "CLIENTE: ..." / "ATENDENTE: ..." lines, merging consecutive turns of the same role;
  2. drops what cannot be labeled (no customer message, no attendant, huge/repetitive session, customer only sent audio/files, too short, duplicate);
  3. if a conversation exceeds the token budget, splits it into overlapping windows (SAME conversation_id: the 02 split
     is always by conversation, never by window);
  4. measures the size (p50/p90/p99) so you can choose max_len before training.
CRM metadata (campaign, source, ids) goes to data/chunks_meta.jsonl, separate from the text: it never enters the prompt.
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MEDIA = re.compile(r"\[(?:AUDIO|ARQUIVO|ENVIADO)\]")


def load_salt(data_dir):
    env = os.environ.get("ANON_SALT")
    if env:
        return env
    p = Path(data_dir) / ".salt"
    if p.exists():
        return p.read_text().strip()
    p.parent.mkdir(parents=True, exist_ok=True)
    salt = hashlib.sha256(os.urandom(32)).hexdigest()
    p.write_text(salt)
    print(f"[info] new salt saved to {p} (do not commit it)")
    return salt


def h(salt, value):
    return hashlib.sha256((salt + str(value)).encode()).hexdigest()[:12]


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0


def build_lines(msgs, max_line_chars):
    """Consecutive turns of the same role become one line; huge lines (sales pitch, bursts) lose the MIDDLE, not the end."""
    lines, last = [], None
    for m in msgs:
        t = " ".join((m.get("text") or "").split())
        if not t:
            continue
        role = m.get("role") or "CLIENTE"
        if role == last:
            lines[-1][1].append(t)
        else:
            lines.append((role, [t]))
            last = role
    out = []
    for role, parts in lines:
        t = " / ".join(parts)
        if len(t) > max_line_chars:
            # keeps the start AND the end: the end of a burst of messages usually decides the outcome
            tail = max_line_chars // 4
            t = t[: max_line_chars - tail].rstrip() + " [...] " + t[-tail:].lstrip()
        out.append(f"{role}: {t}")
    return out


def windows(lines, budget, est, overlap=2):
    out, i = [], 0
    while i < len(lines):
        cur, tot, j = [], 0, i
        while j < len(lines) and (not cur or tot + est(lines[j]) <= budget):
            cur.append(lines[j])
            tot += est(lines[j]) + 1
            j += 1
        out.append(cur)
        if j >= len(lines):
            break
        i = max(j - overlap, i + 1)
    return out


OPENING = re.compile(r"(?i)\b(ol[a\u00e1]|oi|bom dia|boa tarde|boa noite|tudo bem|gostaria|quero|queria|preciso|como|qual|quanto|vi |curso|informa)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/bitrix_msgs.jsonl")
    ap.add_argument("--out", default="data/anon.jsonl")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--budget", type=int, help="text tokens per chunk (default: config max_len - 400)")
    ap.add_argument("--tokenizer", help="e.g. Qwen/Qwen3-8B (needs transformers); without it, estimated from characters")
    ap.add_argument("--min-chars", type=int, default=80)
    ap.add_argument("--max-line-chars", type=int, default=1200)
    ap.add_argument("--overlap", type=int, default=2, help="lines repeated between windows")
    ap.add_argument("--keep-duplicates", action="store_true")
    ap.add_argument("--max-messages", type=int, default=150, help="drops sessions with more messages than this (bot/loop)")
    ap.add_argument("--keep-sem-atendente", action="store_true", help="keep sessions with no attendant turn")
    args = ap.parse_args()

    cfg_path = ROOT / args.config
    max_len = 1536
    if cfg_path.exists():
        import yaml
        max_len = yaml.safe_load(cfg_path.read_text(encoding="utf-8")).get("model", {}).get("max_len", max_len)
    budget = args.budget or max_len - 400

    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)
    est = (lambda t: len(tok.encode(t))) if tok else (lambda t: int(len(t) / 3.3) + 1)

    src = ROOT / args.input
    by_sess, meta = defaultdict(list), {}
    with src.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                by_sess[r["session_id"]].append(r)
                meta.setdefault(r["session_id"], r)
    out_dir = (ROOT / args.out).parent
    salt = load_salt(out_dir)

    drops, seen, chunks, metas = Counter(), set(), [], []
    n_parts_hist = Counter()
    for sid, msgs in by_sess.items():
        msgs.sort(key=lambda m: int(m["message_id"]))
        n_msgs = len(msgs)
        if n_msgs > args.max_messages:
            drops["sessao_gigante"] += 1  # bot, loop or a months-long conversation: it would dominate the dataset with hundreds of windows
            continue
        cl = [m["text"] for m in msgs if m["role"] == "CLIENTE" and m["text"].strip()]
        if len(cl) >= 20 and len(set(cl)) / len(cl) < 0.3:
            drops["repetitiva"] += 1  # customer repeating the same messages (spam/loop)
            continue
        client_text = " ".join(m["text"] for m in msgs if m["role"] == "CLIENTE")
        if not client_text.strip():
            drops["sem_mensagem_do_cliente"] += 1
            continue
        if not re.search(r"[^\W\d_]", MEDIA.sub("", client_text)):
            drops["cliente_so_midia"] += 1
            continue
        if not any(m["role"] == "ATENDENTE" for m in msgs) and not args.keep_sem_atendente:
            drops["sem_atendente"] += 1  # lead who wrote and got no answer: no attendant side
            continue
        lines = build_lines(msgs, args.max_line_chars)
        full = "\n".join(lines)
        if len(full) < args.min_chars:
            drops["muito_curta"] += 1
            continue
        key = hashlib.sha256(re.sub(r"\W+", " ", full.lower()).encode()).hexdigest()
        if key in seen and not args.keep_duplicates:
            drops["duplicada"] += 1
            continue
        seen.add(key)
        parts = windows(lines, budget, est, args.overlap)
        n_parts_hist[len(parts)] += 1
        cid = h(salt, sid)
        for k, p in enumerate(parts, 1):
            text = "\n".join(p)
            chunks.append({
                "id": f"{cid}-{k}", "conversation_id": cid, "text": text, "part": k, "n_parts": len(parts),
                "n_lines": len(p), "est_tokens": est(text),
                "has_att": any(x.startswith("ATENDENTE:") for x in p),
            })
        m0 = meta[sid]
        cl_first = next((m["text"] for m in msgs if m["role"] == "CLIENTE" and m["text"].strip() and m["text"] != "[ARQUIVO]"), "")
        inicio_cortado = bool(cl_first) and len(cl_first) <= 25 and "?" not in cl_first and not OPENING.search(cl_first)
        dts = [m["date"] for m in msgs if m.get("date")]
        metas.append({"inicio_provavelmente_cortado": inicio_cortado, "primeira_fala": msgs[0]["role"], "ultima_fala": msgs[-1]["role"],
                      "conversation_id": cid, "session_id": sid, "chat_id": m0.get("chat_id"), "source": m0.get("source"),
                      "config_id": m0.get("config_id"), "operator_id": m0.get("operator_id"), "status": m0.get("status"),
                      "date_create": m0.get("date_create"), "date_close": m0.get("date_close"),
                      "crm_type": m0.get("crm_type"), "crm_id": m0.get("crm_id"), "message_count": m0.get("message_count")})

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with (out_dir / "chunks_meta.jsonl").open("w", encoding="utf-8") as f:
        for m in metas:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    toks = [c["est_tokens"] for c in chunks]
    report = {
        "sessoes_lidas": len(by_sess), "conversas_mantidas": len(metas), "chunks": len(chunks),
        "descartadas": dict(drops), "janelas_por_conversa": dict(sorted(n_parts_hist.items())),
        "tokens_do_texto": {"p50": pct(toks, .5), "p90": pct(toks, .9), "p99": pct(toks, .99), "max": max(toks, default=0)},
        "orcamento_de_tokens_do_texto": budget, "max_len_do_config": max_len,
        "contagem": "tokenizer " + args.tokenizer if tok else "character estimate (~3.3 per token)",
        "sugestao_max_len": int(math.ceil((pct(toks, .9) + 400) / 64) * 64),
    }
    (out_dir / "chunks_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nok: {len(chunks)} chunks in {out}. Next: python src/02_make_splits.py --input {args.out}")
    print("CRM metadata in", out_dir / "chunks_meta.jsonl", "(raw ids: stays in data/, out of git).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
