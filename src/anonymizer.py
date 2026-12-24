"""Shared anonymization (regex + names + speaker roles).

No automatic method catches everything: proper names, nicknames, addresses, workplaces and
indirect data get through. ALWAYS review the output before sending it to any person, model or API.
"""
import re
from collections import Counter

PATTERNS = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)*")),
    ("URL", re.compile(r"(?:https?://|www\.)\S+")),
    ("SENHA", re.compile(r"\b(?:senha|password)(?:\s+(?:provis[\u00f3o]ria|tempor[\u00e1a]ria|nova))?\s*(?:\u00e9|e|:|=)\s*\S+", re.I)),
    (
        "ENDERECO",
        re.compile(
            r"\b(?:[Rr]ua|[Aa]v\.?|[Aa]venida|[Tt]ravessa|[Aa]lameda|[Pp]ra[c\u00e7]a|[Rr]odovia|[Ee]strada)\s+"
            r"[A-Za-z\u00c0-\u00ff0-9 .'-]{2,40}?(?:,\s*|\s+)(?:n[\u00ba\u00b0o.]*\s*)?\d{1,5}\b"
        ),
    ),
    ("CNPJ", re.compile(r"\b\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}\b")),
    ("CPF", re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b")),
    ("CEP", re.compile(r"\b\d{5}-\d{3}\b")),
    ("CARTAO", re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")),
    (
        "TELEFONE",
        re.compile(r"(?<!\d)(?:\+?55\s?)?(?:\(?\d{2}\)?\s?)?9?\d{4}[-\s]?\d{4}(?!\d)"),
    ),
    ("NUMERO", re.compile(r"(?<!\d)\d{8,}(?!\d)")),
]


_FOOTER = re.compile(r"^[ \t]*Sent from \w+[ \t]*\r?$\n?", re.M | re.I)
_SIZE = re.compile(r"^[ \t]*\d+(?:[.,]\d+)?\s?(?:KB|MB|GB)[ \t]*\r?$\n?", re.M | re.I)
_AUDIO = re.compile(r"^[ \t]*\S+\.(?:mpga|mp3|ogg|opus|m4a|wav|aac)[ \t]*\r?$", re.M | re.I)
_FILE = re.compile(r"^[ \t]*\S+\.(?:pdf|docx?|xlsx?|jpe?g|png|webp|gif|mp4|mov|zip)[ \t]*\r?$", re.M | re.I)


_SPLIT_EXT = re.compile(r"(\S)[ \t]*\r?\n[ \t]*(\.(?:pdf|docx?|xlsx?|jpe?g|png|webp|gif|mp4|mov|zip|mpga|mp3|ogg|opus|m4a|wav|aac))[ \t]*$", re.M | re.I)


_AT = re.compile(r"(?:\[NOME\]|[\w.+-])*@(?:\[NOME\]|[\w.-])*(?:\[NOME\]|\w)|@")


def mask_at(text, counts=None):
    """ANYTHING containing '@' is masked: e-mail (user@domain.xx) becomes [EMAIL]; social handle (@someone) or a lone '@' becomes [CONTA]."""
    counts = counts if counts is not None else Counter()

    def rep(m):
        tok = m.group(0)
        local, _, dom = tok.partition("@")
        if local and "." in dom:
            counts["EMAIL"] += 1
            return "[EMAIL]"
        counts["CONTA"] += 1
        return "[CONTA]"
    return _AT.sub(rep, text), counts


def clean_noise(text, counts=None):
    """Replaces export footers with [ENVIADO] and attachments with markers ([AUDIO], [ARQUIVO]); removes file sizes."""
    counts = counts if counts is not None else Counter()
    # the "Sent from messenger" footer seems to mark ATTENDANT messages (hypothesis, confirm on the export):
    # it becomes the [ENVIADO] marker instead of disappearing, so the chunker can use it as a hint of who is speaking.
    text, n = _FOOTER.subn("[ENVIADO]\n", text); counts["RODAPE"] += n
    text = _SPLIT_EXT.sub(r"\1\2", text)  # file name broken across two lines ("x" + ".pdf")
    text, n = _AUDIO.subn("[AUDIO]", text); counts["AUDIO"] += n
    text, n = _FILE.subn("[ARQUIVO]", text); counts["ARQUIVO"] += n
    text, n = _SIZE.subn("", text); counts["TAMANHO"] += n
    return text, counts


_ACC = {"a": "a\u00e0\u00e1\u00e2\u00e3\u00e4", "e": "e\u00e8\u00e9\u00ea\u00eb", "i": "i\u00ec\u00ed\u00ee\u00ef",
        "o": "o\u00f2\u00f3\u00f4\u00f5\u00f6", "u": "u\u00f9\u00fa\u00fb\u00fc", "c": "c\u00e7", "n": "n\u00f1"}


def _name_pat(n, suffix):
    """Matches regardless of accents ('Jose' = 'Jos\u00e9'); with suffix, accepts up to 5 extra letters ('Tayna' -> 'Taynazinha')."""
    out = "".join(f"[{_ACC[ch]}]" if ch in _ACC else re.escape(ch) for ch in fold(n))
    return out + (r"[^\W\d_]{0,5}" if suffix else "")


def names_regex(names, expand=True, flex_min=4):
    """expand=True: besides the full name, masks each word with 3+ letters ('Maria Souza' -> 'Maria', 'Souza').
    Accent and case insensitive; words with flex_min+ letters (default 4) also match with up to 5 extra letters (nicknames, diminutives); flex_min=99 = whole word only.
    Careful: names that are also common words (Rosa, Flores) mask the common use too."""
    # only names with letters: a contact named "." would become the pattern "\\." and replace every period between words
    base = set()
    for n in names:
        clean = re.sub(r"[^\w\s'-]|[\d_]", " ", n or "")
        clean = " ".join(clean.split())
        if len(re.findall(r"[^\W\d_]", clean)) >= 3 and re.search(r"[^\W\d_]{2,}", clean):
            base.add(clean)
    toks = {t for n in base for t in re.findall(r"[^\W\d_]{3,}", n)} if expand else set()
    pats = [_name_pat(n, False) for n in sorted(base, key=len, reverse=True)]
    pats += [_name_pat(t, len(t) >= flex_min) for t in sorted(toks, key=len, reverse=True)]
    if not pats:
        return None
    return re.compile(r"\b(?:" + "|".join(pats) + r")\b", re.I)


_STOP = {"tudo", "gente", "pessoal", "prezado", "prezada", "professora", "professor", "aluno", "aluna", "cliente",
         "atendente", "obrigado", "obrigada", "bem", "como", "sim", "pois", "boa", "bom", "dia", "tarde", "noite",
         "amigo", "amiga", "querido", "querida", "senhor", "senhora", "doutor", "doutora", "completo", "sua", "seu",
         "equipe", "time", "suporte", "comercial", "curso", "cursos", "pacote", "ola", "oi", "tudo"}
_INTRO_LOWER = re.compile(r"\b(?:meu nome (?:\u00e9|e)|me chamo)\s+([^\W\d_]{3,})", re.I)
_INTRO_CAP = re.compile(r"(?:\b[Ee]u sou (?:a |o )?|\b[Ss]ou (?:a |o )|\b[Aa]qui (?:\u00e9|e) (?:a |o )?)([A-Z\u00c0-\u00dd][a-z\u00e0-\u00ff]{2,})")
_GREET = re.compile(r"\b(?:[Oo]i|[Oo]l\u00e1|[Oo]la|[Bb]om dia|[Bb]oa tarde|[Bb]oa noite)[,!]?\s+([A-Z\u00c0-\u00dd][a-z\u00e0-\u00ff]{2,})\s*[!,.?]")


def fold(w):
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFD", w.lower()) if unicodedata.category(c) != "Mn")


def detect_names(texts):
    """Names said in the text itself: introductions ('me chamo X', 'aqui e a X') and greetings ('Ola, X!').
    Heuristic: catches most, not all; and may occasionally catch a common word."""
    found = set()
    for t in texts:
        for rx in (_INTRO_LOWER, _INTRO_CAP, _GREET):
            for m in rx.finditer(t):
                w = m.group(1)
                if fold(w) not in _STOP:
                    found.add(w)
    return sorted(found)


def role_regex(names):
    return names_regex(names)


_KEEP_AFTER = re.compile(r"\s*(?:%|x\b|(?:quest|hora|aula|tema|corre|reais|real\b|ano|minut|dia|m[e\u00ea]s|p[a\u00e1]gina|m[o\u00f3]dulo|mil\b|kb|mb|gb)\w*)", re.I)
_NUM3 = re.compile(r"(?<![\w\[])(?:\d{1,3}(?:\.\d{3})+|\d{3,})(?:,\d{1,2})?(?![\w\]])")


def mask_numbers(text, counts, strict=False):
    """Numbers with 3+ digits become [NUMERO]. Default mode spares product information, not personal data:
    amounts in reais (R$ 330,00 / 330,00 / 330 reais), counts with a unit (400 questoes, 80 horas), years and dates.
    strict=True masks everything."""
    def rep(m):
        t = m.group(0)
        if not strict:
            before = m.string[max(0, m.start() - 4):m.start()]
            after = m.string[m.end():m.end() + 16]
            if ("," in t or re.search(r"R\$\s*$", before) or before.endswith("/")
                    or _KEEP_AFTER.match(after) or re.fullmatch(r"(?:19|20)\d\d", t)):
                return t
        counts["NUMERO"] += 1
        return "[NUMERO]"
    return _NUM3.sub(rep, text)


def scrub_regex(text, counts=None, names=None, clients=None, attendants=None, strict_numbers=False):
    """Order: roles (CLIENTE/ATENDENTE) -> patterns (CPF, phone...) -> generic names."""
    counts = counts if counts is not None else Counter()
    text, counts = clean_noise(text, counts)
    text, counts = mask_at(text, counts)  # general rule: everything with "@" goes, before anything else
    for label, rx in PATTERNS:  # e-mail/URL/CPF first: a name inside an e-mail must not break the pattern
        text, n = rx.subn(f"[{label}]", text)
        counts[label] += n
    for label, group in (("CLIENTE", clients), ("ATENDENTE", attendants)):
        rx = role_regex(group or [])
        if rx is not None:
            text, n = rx.subn("[NOME]", text)
            counts["NOME"] += n
    rx = names_regex(names or [])
    if rx is not None:
        text, n = rx.subn("[NOME]", text)
        counts["NOME"] += n
    if re.fullmatch(r"\W*\d{5,10}\W*", text):  # message that is only a code/password ("123456")
        text, counts["CODIGO"] = "[CODIGO]", counts["CODIGO"] + 1
    text = mask_numbers(text, counts, strict_numbers)
    return text, counts


_SPEAKER = re.compile(r"^(?:\[[^\]]*\]\s*|\d{1,2}/\d{1,2}/\d{2,4}[ ,\-]+\d{1,2}:\d{2}(?::\d{2})?\s*[-–]?\s*)?([^:\n\[\]]{1,40}):\s", re.M)


def detect_speakers(text):
    """'Name:' prefixes at the start of lines (common WhatsApp/CRM export format)."""
    c = Counter(m.group(1).strip() for m in _SPEAKER.finditer(text))
    return [s for s, _ in c.most_common(6)]
