#!/usr/bin/env python
"""TARGETED search for new conversations in the CRM for round 2 (READ ONLY, no message text).

Why: a random new pool has almost none of the cases that hurt the 4B's F1 the most (stage=lost,
outcome=no sale/support/sale, purchase vs product question boundary). The DEAL stage in the CRM is used only
as a HINT TO CHOOSE which conversations to label. It is NOT a label: conversations are labeled blind,
following the label definitions, without seeing the CRM stage.

Only read methods are used: imopenlines.v2.Session.list and crm.deal.list (fields ID, STAGE_ID, CATEGORY_ID,
STAGE_SEMANTIC_ID). Pace: same as the exporter (1 call every 0.6 s; up to 2/s). The webhook URL is a SECRET:
environment variable BITRIX_WEBHOOK (or .env), never in a chat.

Step 1 - list and select (stores no text):
  python src/00c_target_candidates.py --since YYYY-MM-DD --quota "perdido_crm=20,sem_interesse=15,aguardando=10,ganho=15,suporte=15,aleatorio=25"
  -> data/alvo/candidatos_meta.jsonl (all candidates, metadata only), data/alvo/sessions.txt (the selection),
     data/alvo/selecao_resumo.json (count per hint)
Step 2 - export the text of the selection only (anonymized, with the same CRM exporter, not included here).
Step 3 - chunks in a SEPARATE FOLDER (00b writes chunks_meta.jsonl next to the output; do not overwrite the one in data/):
  python src/00b_prepare_chunks.py --input data/alvo/bitrix_msgs_alvo.jsonl --out data/alvo/anon_alvo.jsonl
Already excluded: sessions already exported (data/bitrix_msgs.jsonl) and deals (crm_id) that appear in gold.
"""
import argparse
import importlib.util
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("exp", ROOT / "src" / "00_export_bitrix.py")
exp = importlib.util.module_from_spec(spec)
sys.modules["exp"] = exp
spec.loader.exec_module(exp)

# Hints (NOT labels): stages of the SALES funnel (CATEGORY_ID 0) mapped in the CRM.
PISTAS = [
    ("perdido_crm", lambda d: d.get("STAGE_ID") == "LOSE" or str(d.get("STAGE_ID", "")).endswith(":LOSE") or d.get("STAGE_SEMANTIC_ID") == "F"),
    ("sem_interesse", lambda d: d.get("STAGE_ID") == "UC_4V7G66"),
    ("aguardando", lambda d: d.get("STAGE_ID") == "UC_E18WPZ"),
    ("ganho", lambda d: d.get("STAGE_SEMANTIC_ID") == "S" or d.get("STAGE_ID") in ("WON", "UC_WXF5HT")),
    ("suporte", lambda d: str(d.get("CATEGORY_ID")) == "30" or d.get("STAGE_ID") == "FINAL_INVOICE"),
]


def conv_of(i):
    return i.rsplit("-", 1)[0]


def seen_sessions():
    out = set()
    f = ROOT / "data" / "bitrix_msgs.jsonl"
    with f.open(encoding="utf-8") as fh:
        for line in fh:
            if '"session_id"' in line:
                try:
                    out.add(int(json.loads(line)["session_id"]))
                except Exception:
                    pass
    return out


def gold_crm_ids():
    meta = {}
    with (ROOT / "data" / "chunks_meta.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                m = json.loads(line)
                meta[m["conversation_id"]] = m
    gold = [json.loads(l)["id"] for l in (ROOT / "data" / "gold_unlabeled.jsonl").open(encoding="utf-8") if l.strip()]
    return {meta[conv_of(i)].get("crm_id") for i in gold if conv_of(i) in meta} - {None}


def deals(ids):
    """crm.deal.list in batches of 50 ('@ID' = IN). Returns {id: fields}; {} if the webhook has no crm scope."""
    out = {}
    ids = sorted(set(ids))
    for k in range(0, len(ids), 50):
        lote = ids[k:k + 50]
        print(f"  negocios {k + len(lote)}/{len(ids)}", flush=True)
        try:
            res = exp.call("crm.deal.list", {"filter": {"@ID": lote},
                                              "select": ["ID", "STAGE_ID", "CATEGORY_ID", "STAGE_SEMANTIC_ID", "CLOSED"]}).get("result", [])
        except RuntimeError as e:
            print(f"  warning: crm.deal.list unavailable ({str(e)[:100]}); no CRM hint", file=sys.stderr)
            return {}
        for d in res:
            out[int(d["ID"])] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default=None, required=True, help="AAAA-MM-DD")
    ap.add_argument("--until", help="AAAA-MM-DD (padrao: hoje)")
    ap.add_argument("--min-messages", type=int, default=6)
    ap.add_argument("--max-messages", type=int, default=150)
    ap.add_argument("--quota", default="perdido_crm=20,sem_interesse=15,aguardando=10,ganho=15,suporte=15,aleatorio=25")
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--interval", type=float, default=exp.MIN_INTERVAL)
    args = ap.parse_args()
    exp._state["interval"] = max(0.5, args.interval)
    since = datetime.strptime(args.since, "%Y-%m-%d").replace(tzinfo=exp.TZ)
    until = (datetime.strptime(args.until, "%Y-%m-%d") + timedelta(days=1)).replace(tzinfo=exp.TZ) if args.until else datetime.now(exp.TZ)

    vistas, gcrm = seen_sessions(), gold_crm_ids()
    print(f"already exported: {len(vistas)} sessions; gold deals excluded: {len(gcrm)}")
    cand, lidas = [], 0
    for s in exp.list_sessions(since, until, None, None):
        lidas += 1
        if lidas % 200 == 0:
            print(f"  read {lidas} sessions (up to {s.get('dateCreate')}); new candidates so far: {len(cand)}", flush=True)
        n = s.get("messageCount") or 0
        if int(s["id"]) in vistas or n < args.min_messages or n > args.max_messages:
            continue
        crm = s.get("crmEntityId")
        if crm is not None and int(crm) in gcrm:
            continue
        cand.append(s)
    print(f"candidatas novas: {len(cand)}")
    dmap = deals([s["crmEntityId"] for s in cand if str(s.get("crmEntityType", "")).lower() == "deal" and s.get("crmEntityId")])
    print(f"deals read from the CRM: {len(dmap)}")

    meta = []
    for s in cand:
        d = dmap.get(int(s["crmEntityId"])) if s.get("crmEntityId") else None
        tags = [nome for nome, f in PISTAS if d and f(d)]
        meta.append({"session_id": int(s["id"]), "crm_id": s.get("crmEntityId"), "status": s.get("status"),
                     "message_count": s.get("messageCount"), "date_create": s.get("dateCreate"), "date_close": s.get("dateClose"),
                     "stage_id": (d or {}).get("STAGE_ID"), "category_id": (d or {}).get("CATEGORY_ID"), "tags": tags})
    out = ROOT / "data" / "alvo"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "candidatos_meta.jsonl").open("w", encoding="utf-8") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    disp = Counter(t for m in meta for t in m["tags"])
    print("candidates per hint (a session may have more than one):", dict(disp), "| no hint:", sum(1 for m in meta if not m["tags"]))

    rnd = random.Random(args.seed)
    rnd.shuffle(meta)
    cotas = [(p.split("=")[0], int(p.split("=")[1])) for p in args.quota.split(",") if p.strip()]
    pegas, feitas = {}, Counter()
    for nome, n in cotas:
        for m in meta:
            if feitas[nome] >= n:
                break
            if m["session_id"] in pegas:
                continue
            if nome == "aleatorio" or nome in m["tags"]:
                pegas[m["session_id"]] = nome
                feitas[nome] += 1
    (out / "sessions.txt").write_text("\n".join(str(k) for k in pegas) + "\n")
    resumo = {"pedido": dict(cotas), "obtido": dict(feitas), "total": len(pegas),
              "faltou": {n: q - feitas[n] for n, q in cotas if feitas[n] < q}}
    (out / "selecao_resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2))
    print("selecao:", json.dumps(resumo, ensure_ascii=False))


if __name__ == "__main__":
    main()
