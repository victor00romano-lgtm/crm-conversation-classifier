#!/usr/bin/env python
"""Anonymizes in the terminal: PASTE a conversation as a block, finish with a line 'FIM',
and it returns the anonymized text to copy.

  python tools/anon_paste.py [--names-file names.txt] [--copy]

Commands (type them alone on a line, before pasting the conversation):
  :cliente Customer Name        replaces that name with CLIENTE (for the whole session)
  :atendente Attendant Name     replaces it with ATENDENTE
  :nome Someone                 replaces it with [NOME]
  :ver                          lists the current settings
  :sair                         quits
Tip: the script detects the 'Name:' prefixes of the conversation and suggests the commands above.
ALWAYS read the output before sharing it: names, addresses and indirect data can get through.
"""
import argparse
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from anonymizer import detect_speakers, scrub_regex  # noqa: E402


def copy_to_clipboard(text):
    for cmd in (["clip"], ["pbcopy"], ["xclip", "-selection", "clipboard"]):
        try:
            subprocess.run(cmd, input=text.encode("utf-16le" if cmd[0] == "clip" else "utf-8"), check=True)
            return True
        except Exception:
            continue
    return False


def read_block():
    print("\nPaste the conversation and finish with a line containing only FIM (or commands starting with ':'):")
    lines = []
    while True:
        line = sys.stdin.readline()
        if line == "":  # EOF
            return None if not lines else "".join(lines)
        s = line.strip()
        if not lines and s.startswith(":"):
            return s
        if s.upper() == "FIM":
            return "".join(lines)
        lines.append(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names-file")
    ap.add_argument("--copy", action="store_true", help="copies the output to the clipboard")
    args = ap.parse_args()

    names, clients, attendants = [], [], []
    if args.names_file:
        names = [n.strip() for n in Path(args.names_file).read_text(encoding="utf-8").splitlines() if n.strip()]

    while True:
        block = read_block()
        if block is None:
            break
        if block.startswith(":"):
            cmd, _, arg = block.partition(" ")
            arg = arg.strip()
            if cmd == ":sair":
                break
            elif cmd == ":cliente" and arg:
                clients.append(arg)
            elif cmd == ":atendente" and arg:
                attendants.append(arg)
            elif cmd == ":nome" and arg:
                names.append(arg)
            elif cmd == ":ver":
                print("clientes:", clients, "| atendentes:", attendants, "| nomes:", names)
            else:
                print("unknown command")
            continue
        if not block.strip():
            continue

        speakers = detect_speakers(block)
        counts = Counter()
        text, counts = scrub_regex(block, counts, names=names, clients=clients, attendants=attendants)

        print("\n" + "=" * 70 + "\nANONIMIZADO\n" + "=" * 70)
        print(text.rstrip())
        print("=" * 70)
        print("substituicoes:", {k: v for k, v in counts.items() if v})
        pending = [s for s in speakers if s not in clients and s not in attendants and s not in names]
        if pending:
            print("speakers detected and NOT masked yet:", pending)
            print("  use  :cliente NAME  or  :atendente NAME  and paste the conversation again.")
        print("REVIEW before sharing: names/addresses/indirect data may have got through.")
        if args.copy:
            print("(copied to the clipboard)" if copy_to_clipboard(text) else "(could not copy)")


if __name__ == "__main__":
    main()
