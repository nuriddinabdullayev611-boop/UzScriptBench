"""Transliteration quality on the full benchmark text: word- and character-level round-trip error rates,
plus a categorised list of every word that does not survive the round trip.

usage (needs internet for the datasets): python translit_eval.py OUT_DIR
"""
import sys, os, re, collections
import pandas as pd
from datasets import load_dataset
from uztranslit import convert, normalize_lat

WORD = re.compile(r"\w[\wʻʼ]*")


def lev(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def category(w):
    if any(ch.isdigit() for ch in w):
        return "contains digits"
    if w.isupper() and len(w) > 1:
        return "all-caps abbreviation"
    if w[0].isupper():
        return "capitalised (name or sentence start)"
    if "ts" in w.lower():
        return "t+s sequence"
    if re.search(r"[cwq]", w.lower()) and not w.lower().startswith("q"):
        return "foreign letter (c/w)"
    return "other common word"


def main(out):
    os.makedirs(out, exist_ok=True)
    sib = load_dataset("Davlan/sib200", "uzn_Latn", split="test")
    bele = load_dataset("facebook/belebele", "uzn_Latn", split="test")
    texts = list(sib["text"]) + sorted(set(bele["flores_passage"])) + list(bele["question"]) + \
        [bele[i][f"mc_answer{k}"] for i in range(len(bele)) for k in range(1, 5)]
    texts = [normalize_lat(t) for t in texts]
    rows, errs = [], collections.Counter()
    for tgt in ("CYR", "LAT26"):
        n_w = n_we = n_c = n_ce = 0
        for t in texts:
            back = convert(convert(t, "LAT", tgt), tgt, "LAT")
            wa, wb = WORD.findall(t), WORD.findall(back)
            n_w += len(wa)
            for x, y in zip(wa, wb):
                if x != y:
                    n_we += 1
                    errs[(tgt, x, y, category(x))] += 1
            n_c += len(t)
            n_ce += lev(t, back) if t != back else 0
        rows.append(dict(target=tgt, texts=len(texts), words=n_w, word_errors=n_we, WER=n_we / n_w,
                         chars=n_c, char_edits=n_ce, CER=n_ce / n_c))
    pd.DataFrame(rows).to_csv(f"{out}/translit_quality.csv", index=False)
    e = pd.DataFrame([dict(target=k[0], word=k[1], round_trip=k[2], category=k[3], count=v) for k, v in errs.items()])
    e.sort_values(["target", "count"], ascending=[True, False]).to_csv(f"{out}/translit_errors.csv", index=False)
    print(pd.DataFrame(rows))
    print(e.groupby(["target", "category"])["count"].sum())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/content/drive/MyDrive/UzScriptBench_v2")
