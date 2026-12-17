"""Uzbek three-way transliterator: CYR (1940 Cyrillic), LAT (1995 Latin), LAT26 (2026 Latin, ÖRQ-1184).

LAT26 changes vs LAT: Oʻ->Ö, Gʻ->Ğ, Sh->Ş, Ch->Ç; 'ng' is no longer a letter (written n+g as before).
"""
import re

APOS = "ʻ‘’'`ʼ"          # variants used for oʻ/gʻ in real LAT text
OKINA = "ʻ"                              # ʻ (canonical for oʻ, gʻ)
TUTUQ = "ʼ"                              # ʼ (glottal stop / ayirish belgisi)
VOWELS_CYR = set("аеёиоуўэюяАЕЁИОУЎЭЮЯ")

_CYR_SIMPLE = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "ж": "j", "з": "z", "и": "i", "й": "y",
    "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t",
    "у": "u", "ф": "f", "х": "x", "ҳ": "h", "қ": "q", "ғ": "g" + OKINA, "ў": "o" + OKINA,
    "ш": "sh", "ч": "ch", "ё": "yo", "ю": "yu", "я": "ya", "э": "e", "ъ": TUTUQ, "ь": "", "щ": "sh",
    "ы": "i",
}


def _case(src: str, out: str, nxt: str) -> str:
    if not src.isupper() or not out:
        return out
    # all-caps word -> SH; title case -> Sh
    if len(out) > 1 and nxt and nxt.isupper():
        return out.upper()
    return out[0].upper() + out[1:]


def cyr_to_lat(text: str) -> str:
    res = []
    for i, ch in enumerate(text):
        lo = ch.lower()
        prev = text[i - 1] if i else ""
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if lo == "е":
            word_start = not prev.isalpha()
            out = "ye" if (word_start or prev in VOWELS_CYR or prev.lower() in "ъь") else "e"
        elif lo == "ц":
            out = "ts" if prev in VOWELS_CYR else "s"
        elif lo in _CYR_SIMPLE:
            out = _CYR_SIMPLE[lo]
        else:
            res.append(ch)
            continue
        res.append(_case(ch, out, nxt))
    return "".join(res)


def normalize_lat(text: str) -> str:
    """Unify apostrophe variants: oʻ/gʻ get U+02BB, other apostrophes become tutuq U+02BC."""
    text = re.sub(r"([OoGg])[" + re.escape(APOS) + "]", lambda m: m.group(1) + OKINA, text)
    return re.sub(r"(?<=\w)['’`](?=\w)", TUTUQ, text)


def lat_to_lat26(text: str) -> str:
    t = normalize_lat(text)
    t = t.replace("O" + OKINA, "Ö").replace("o" + OKINA, "ö")
    t = t.replace("G" + OKINA, "Ğ").replace("g" + OKINA, "ğ")
    for a, b in (("SH", "Ş"), ("Sh", "Ş"), ("sh", "ş"), ("CH", "Ç"), ("Ch", "Ç"), ("ch", "ç")):
        t = t.replace(a, b)
    return t


def lat26_to_lat(text: str) -> str:
    t = text
    for a, b in (("Ö", "O" + OKINA), ("ö", "o" + OKINA), ("Ğ", "G" + OKINA), ("ğ", "g" + OKINA),
                 ("ş", "sh"), ("ç", "ch")):
        t = t.replace(a, b)
    # capital Ş/Ç: Sh/Ch in title case, SH/CH inside all-caps words
    t = re.sub(r"Ş(?=[A-ZÖĞŞÇ])", "SH", t).replace("Ş", "Sh")
    t = re.sub(r"Ç(?=[A-ZÖĞŞÇ])", "CH", t).replace("Ç", "Ch")
    return t


_LAT_TO_CYR = [
    ("o" + OKINA, "ў"), ("g" + OKINA, "ғ"), ("sh", "ш"), ("ch", "ч"), ("yo", "ё"), ("yu", "ю"),
    ("ya", "я"), ("ye", "е"), ("ts", "ц"), (TUTUQ, "ъ"),
    ("a", "а"), ("b", "б"), ("v", "в"), ("g", "г"), ("d", "д"), ("e", "е"), ("j", "ж"), ("z", "з"),
    ("i", "и"), ("y", "й"), ("k", "к"), ("l", "л"), ("m", "м"), ("n", "н"), ("o", "о"), ("p", "п"),
    ("r", "р"), ("s", "с"), ("t", "т"), ("u", "у"), ("f", "ф"), ("x", "х"), ("h", "ҳ"), ("q", "қ"),
    ("c", "к"), ("w", "в"),
]


def lat_to_cyr(text: str) -> str:
    """LAT->CYR. Ambiguous digraphs (s+h, y+e in loans, e vs э) are resolved by a default rule;
    word-initial 'e' -> 'э'. Use the exception list for names/loans."""
    t = normalize_lat(text)
    out, i = [], 0
    while i < len(t):
        for lat, cyr in _LAT_TO_CYR:
            seg = t[i:i + len(lat)]
            if seg.lower() == lat:
                prev = t[i - 1] if i else ""
                if lat == "e" and not prev.isalpha():
                    cyr = "э"
                out.append(cyr.upper() if seg[0].isupper() else cyr)
                i += len(lat)
                break
        else:
            out.append(t[i])
            i += 1
    return "".join(out)


def convert(text: str, src: str, tgt: str) -> str:
    if src == tgt:
        return text
    to_lat = {"CYR": cyr_to_lat, "LAT": normalize_lat, "LAT26": lat26_to_lat}[src](text)
    return {"CYR": lat_to_cyr, "LAT": lambda x: x, "LAT26": lat_to_lat26}[tgt](to_lat)


def mix(text: str, scripts: list, rate: float, seed: int = 0, src: str = "LAT") -> str:
    """Mixed-script variant: each word switched to a random other script with probability `rate`."""
    import random
    rng = random.Random(seed)
    parts = re.split(r"(\w[\wʻʼ]*)", text)
    for k in range(1, len(parts), 2):
        if rng.random() < rate:
            parts[k] = convert(parts[k], src, rng.choice([s for s in scripts if s != src]))
    return "".join(parts)


_CYR_RE = re.compile(r"[\u0400-\u04FF]")
_L26_RE = re.compile(r"[öÖğĞşŞçÇ]")


def detect_script(word: str) -> str:
    """Script of a single word: CYR if it has a Cyrillic letter, LAT26 if it has ö/ğ/ş/ç, else LAT."""
    if _CYR_RE.search(word):
        return "CYR"
    if _L26_RE.search(word):
        return "LAT26"
    return "LAT"


def normalize_mixed(text: str) -> str:
    """Map mixed-script text to the 1995 Latin standard word by word (transliterate-then-prompt)."""
    parts = re.split(r"(\w[\wʻʼ]*)", text)
    for k in range(1, len(parts), 2):
        parts[k] = convert(parts[k], detect_script(parts[k]), "LAT")
    return normalize_lat("".join(parts))
