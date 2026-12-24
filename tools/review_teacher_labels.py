#!/usr/bin/env python3
"""Reviews teacher labels in the terminal and shows percentages per field.

  python3 tools/review_teacher_labels.py             review (resumes where it stopped)
  python3 tools/review_teacher_labels.py --resumo    only show the percentages

For each field: Enter = accept the teacher | number = change | ? = definition
               c = show the conversation again | v = go back one item | m = percentages | q = quit (complete items are already saved)
The original is not modified: output goes to data/training_alvo_100_revisado.jsonl.
"""
import argparse
import json
import re
import sys
import textwrap
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def write_jsonl(path, rows):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def load_fields():
    """Same options and same order (numbering) as config.yaml, without depending on PyYAML."""
    fields, inside = {}, False
    for line in (ROOT / "config.yaml").read_text(encoding="utf-8").splitlines():
        if re.match(r"\s+fields:\s*$", line):
            inside = True
            continue
        if inside:
            m = re.match(r"\s{4}(\w+):\s*\[([^\]]*)\]", line)
            if not m:
                break
            fields[m.group(1)] = [v.strip() for v in m.group(2).split(",")]
    if not fields:
        sys.exit("task.fields not found in config.yaml")
    return fields


def definition(name):
    path = ROOT / "docs/label-definitions.md"
    if not path.exists():
        return "(definitions file not found)"
    m = re.search(rf"^## {name}\b.*?(?=^## |\Z)", path.read_text(encoding="utf-8"), re.M | re.S)
    extra = [l for l in path.read_text(encoding="utf-8").splitlines() if l.startswith(f"- **{name}")]
    return ((m.group(0).strip() if m else "(no section)") + ("\nRegra v1:\n" + "\n".join(extra) if extra else ""))


def notes(name, options):
    """Comment on each option (table or list in the definitions file) and the field tie-break rules."""
    path = ROOT / "docs/label-definitions.md"
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    m = re.search(rf"^## {name}\b.*?(?=^## |\Z)", text, re.M | re.S)
    section = m.group(0) if m else ""
    per_option = {}
    for line in section.splitlines():
        row = re.match(r"\|\s*(\w+)\s*\|\s*(.+?)\s*\|\s*$", line) or re.match(r"- `(\w+)`:\s*(.+)", line)
        if row and row.group(1) in options:
            per_option[row.group(1)] = row.group(2).replace("`", "")
    rules = [l for l in section.splitlines() if l.startswith(("Desempate", "Regra", "Pedido de"))]
    rules += [l for l in text.splitlines() if l.startswith(f"- **{name}")]
    return per_option, [r.replace("**", "").replace("`", "").lstrip("- ") for r in rules]


def show_field(name, options, deepseek, mine, gold):
    def pct(rows, value):
        return f"{100 * sum(r['labels'].get(name) == value for r in rows) / len(rows):.0f}%" if rows else "-"

    per_option, rules = notes(name, options)
    print(f"\n=== {name} ===   (% DeepSeek | voce | gold)")
    for n, value in enumerate(options, 1):
        print(f"  {n}) {value:22} {pct(deepseek, value):>4} | {pct(mine, value):>4} | {pct(gold, value):>4}")
        if value in per_option:
            print(textwrap.fill(per_option[value], width=96, initial_indent="       ", subsequent_indent="       "))
    for rule in rules:
        print(textwrap.fill("> " + rule, width=96, initial_indent="  ", subsequent_indent="    "))


def show_text(text):
    for line in text.splitlines():
        print(textwrap.fill(line, width=100, subsequent_indent="    ") if line.strip() else "")
    print("-" * 80)


def summary(fields, deepseek, mine, gold):
    def pct(rows, field, value):
        return f"{100 * Counter(r['labels'].get(field) for r in rows)[value] / len(rows):5.1f}%" if rows else "    -"

    print(f"\n{'':28}DeepSeek({len(deepseek)})  Voce({len(mine)})  Gold humano({len(gold)})")
    for field, options in fields.items():
        print(field)
        for i, value in enumerate(options, 1):
            print(f"  {i}) {value:23}{pct(deepseek, field, value):>10}{pct(mine, field, value):>10}{pct(gold, field, value):>12}")
    if mine:
        original = {r["id"]: r["labels"] for r in deepseek}
        print("\nQuanto voce trocou:")
        for field in fields:
            changed = sum(r["labels"][field] != original[r["id"]].get(field) for r in mine)
            print(f"  {field:20}{changed:3d} of {len(mine)}")
    print("\nGold is only a reference: this batch was picked on purpose (many 'lost' in the CRM),")
    print("so the percentages do NOT have to match. Label from the text.")


def main():
    ap = argparse.ArgumentParser(description="Reviews teacher labels in the terminal.")
    ap.add_argument("--entrada", default=str(ROOT / "data/training_alvo_100_deepseek.jsonl"))
    ap.add_argument("--saida", default=str(ROOT / "data/training_alvo_100_revisado.jsonl"))
    ap.add_argument("--resumo", action="store_true")
    a = ap.parse_args()
    if Path(a.entrada).resolve() == Path(a.saida).resolve():
        sys.exit("the output cannot be the same file as the input")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    fields, out = load_fields(), Path(a.saida)
    items = read_jsonl(Path(a.entrada))
    if not items:
        sys.exit(f"empty or missing file: {a.entrada}")
    gold = read_jsonl(ROOT / "data/gold_final_150.jsonl")
    done = {r["id"]: r for r in read_jsonl(out)}
    mine = lambda: [done[it["id"]] for it in items if it["id"] in done]
    if a.resumo:
        summary(fields, items, mine(), gold)
        return

    i = next((k for k, it in enumerate(items) if it["id"] not in done), len(items))
    while i < len(items):
        item = items[i]
        previous = done.get(item["id"], {}).get("labels", {})
        print("\n" + "=" * 80 + f"\nitem {i + 1}/{len(items)}   ({len(done)} reviewed)\n" + "-" * 80)
        show_text(item["text"])
        chosen, back = {}, False
        for field, options in fields.items():
            current = previous.get(field) or item["labels"].get(field)
            show_field(field, options, items, mine(), gold)
            mark = f"{options.index(current) + 1}) {current}" if current in options else f"{current} (INVALID, choose)"
            while True:
                who = "voce" if field in previous else "DeepSeek"
                k = input(f"  {who}: {mark}   [Enter aceita] > ").strip().lower()
                if k == "" and current in options:
                    chosen[field] = current
                elif k.isdigit() and 1 <= int(k) <= len(options):
                    chosen[field] = options[int(k) - 1]
                elif k in options:
                    chosen[field] = k
                elif k == "?":
                    print(definition(field))
                    continue
                elif k == "c":
                    show_text(item["text"])
                    continue
                elif k == "m":
                    summary(fields, items, mine(), gold)
                    continue
                elif k == "v":
                    back = True
                elif k == "q":
                    print(f"saved: {len(done)}/{len(items)} in {out}")
                    return
                else:
                    print("  invalid option")
                    continue
                break
            if back:
                break
        if back:
            i = max(0, i - 1)
            continue
        done[item["id"]] = {"id": item["id"], "text": item["text"], "labels": chosen}
        write_jsonl(out, mine())  # saves after each item
        i += 1

    summary(fields, items, mine(), gold)
    print(f"\ndone: {len(done)}/{len(items)} in {out}")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nquit; complete items are already saved.")
