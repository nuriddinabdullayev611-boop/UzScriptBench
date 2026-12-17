# UzScriptBench v2 — unified, resumable evaluation (Google Colab, one T4 GPU).
# Every model sees the identical items: SIB-200 uzn_Latn test (204) + Belebele uzn_Latn test (900).
# Raw per-item predictions and per-option log-probabilities are written to Google Drive
# after every (model, condition, task) block, so a disconnected session resumes where it stopped.
import os, sys, subprocess, json, time, gc, platform, re, hashlib

subprocess.run([sys.executable, "-m", "pip", "-q", "install", "-U", "transformers", "accelerate",
                "datasets", "bitsandbytes", "sentencepiece", "protobuf"], check=False)
if not os.path.exists("/content/UzScriptBench"):
    subprocess.run(["git", "clone", "-q", "https://github.com/nuriddinabdullayev611-boop/UzScriptBench",
                    "/content/UzScriptBench"], check=True)
sys.path.insert(0, "/content/UzScriptBench/code")

import torch, numpy as np, pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import transformers
from uztranslit import convert, normalize_lat, mix, normalize_mixed

try:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = "/content/drive/MyDrive/UzScriptBench_v2"
except Exception as e:
    print("Drive not mounted, writing locally:", e)
    OUT = "/content/UzScriptBench_v2"
os.makedirs(OUT, exist_ok=True)
PHASES = os.environ.get("UZSB_PHASES", "1,2,3,4").split(",")

# ------------------------------------------------------------------ models
SMALL = ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct",
         "microsoft/Phi-3.5-mini-instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct"]
BIG = ["Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3-8B",
       "unsloth/Meta-Llama-3.1-8B-Instruct"]      # ungated mirror of meta-llama/Llama-3.1-8B-Instruct
RUNS = [(m, "fp16") for m in SMALL] + [(m, "nf4") for m in BIG]
QUANT_CONTROL = [("Qwen/Qwen2.5-1.5B-Instruct", "nf4"), ("Qwen/Qwen2.5-3B-Instruct", "nf4"),
                 ("microsoft/Phi-3.5-mini-instruct", "nf4")]
LETTERS = "ABCDEFG"

# ------------------------------------------------------------------ data
sib = load_dataset("Davlan/sib200", "uzn_Latn", split="test")
bele = load_dataset("facebook/belebele", "uzn_Latn", split="test")
SIB_LABELS = sorted(set(sib["category"]))
print(len(sib), "SIB-200 items;", len(bele), "Belebele items;", SIB_LABELS)

CORE = ["LAT", "CYR", "LAT26", "MIX30_s0"]
RQ4 = ["CYR2LAT", "LAT26_2LAT", "MIX30_s0_2LAT"]
MIXC = [f"MIX{r}_s{s}" for s in (0, 1, 2) for r in (10, 20, 30, 50, 70, 90)]
PERM = ["PERM_LAT", "PERM_CYR"]


def render(text, cond, seed):
    """Text of one field under a condition. `seed` is item-and-field specific."""
    base = cond[5:] if cond.startswith("PERM_") else cond
    lat = normalize_lat(text)
    if base == "LAT":
        return lat
    if base == "CYR":
        return convert(lat, "LAT", "CYR")
    if base == "LAT26":
        return convert(lat, "LAT", "LAT26")
    if base == "CYR2LAT":
        return convert(convert(lat, "LAT", "CYR"), "CYR", "LAT")
    if base == "LAT26_2LAT":
        return convert(convert(lat, "LAT", "LAT26"), "LAT26", "LAT")
    m = re.fullmatch(r"MIX(\d+)_s(\d+)(_2LAT)?", base)
    if m:
        rate, s = int(m.group(1)) / 100, int(m.group(2))
        # seed 0 reproduces the v1 MIX30 items exactly
        out = mix(lat, ["LAT", "CYR", "LAT26"], rate, seed=seed + 1_000_003 * s)
        return normalize_mixed(out) if m.group(3) else out
    raise ValueError(cond)


def build_items(task, cond):
    rows = []
    if task == "sib200":
        opts = "\n".join(f"{LETTERS[k]}. {lab}" for k, lab in enumerate(SIB_LABELS))
        for i, ex in enumerate(sib):
            rows.append(dict(id=i, n_opt=len(SIB_LABELS), gold=SIB_LABELS.index(ex["category"]),
                prompt=f"Classify the topic of the Uzbek sentence.\nSentence: {render(ex['text'], cond, i)}\n"
                       f"{opts}\nAnswer with one letter.\nAnswer:"))
    else:
        shift = 1 if cond.startswith("PERM_") else 0   # cyclic option shift: A<-B, B<-C, ...
        for i, ex in enumerate(bele):
            o = [render(ex[f"mc_answer{k}"], cond, i * 10 + k) for k in range(1, 5)]
            order = [(k + shift) % 4 for k in range(4)]
            gold = order.index(int(ex["correct_answer_num"]) - 1)
            opts = "\n".join(f"{LETTERS[j]}. {o[order[j]]}" for j in range(4))
            rows.append(dict(id=i, n_opt=4, gold=gold,
                prompt=f"Read the Uzbek passage and answer the question.\nPassage: "
                       f"{render(ex['flores_passage'], cond, i)}\nQuestion: {render(ex['question'], cond, i + 5000)}"
                       f"\n{opts}\nAnswer with one letter.\nAnswer:"))
    return rows


# ------------------------------------------------------------------ environment record
def env_record():
    from huggingface_hub import model_info
    rec = dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", models={})
    for m, _ in RUNS + QUANT_CONTROL:
        try:
            rec["models"][m] = model_info(m).sha
        except Exception as e:
            rec["models"][m] = f"unknown ({e.__class__.__name__})"
    json.dump(rec, open(f"{OUT}/environment.json", "w"), indent=1)
    print(rec)


# ------------------------------------------------------------------ scoring
def chat_text(tok, prompt):
    msgs = [{"role": "user", "content": prompt}]
    kw = dict(tokenize=False, add_generation_prompt=True)
    try:
        t = tok.apply_chat_template(msgs, enable_thinking=False, **kw)   # Qwen3: non-thinking mode
    except TypeError:
        t = tok.apply_chat_template(msgs, **kw)
    return t + "The answer is"


def letter_ids(tok, n):
    return [tok.encode(" " + L, add_special_tokens=False)[-1] for L in LETTERS[:n]]


def letter_check(tok, name):
    rows = []
    for L in LETTERS:
        sp, ns = tok.encode(" " + L, add_special_tokens=False), tok.encode(L, add_special_tokens=False)
        rows.append(dict(model=name, letter=L, ids_space=str(sp), ids_nospace=str(ns),
                         single_token=len(sp) == 1, piece=tok.convert_ids_to_tokens(sp[-1])))
    ids = [r["ids_space"] for r in rows]
    for r in rows:
        r["unique"] = ids.count(r["ids_space"]) == 1
    return rows


def load(name, prec):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = dict(device_map="auto")
    if prec == "nf4":
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float16)
    else:
        kw["torch_dtype"] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(name, **kw).eval()
    return tok, model


@torch.no_grad()
def score_texts(tok, model, texts, n_opt, bs):
    """Log-softmax over the full vocabulary at the next position, restricted to the option letters."""
    ids = letter_ids(tok, n_opt)
    order = sorted(range(len(texts)), key=lambda k: len(texts[k]))
    out = [None] * len(texts)
    i = 0
    while i < len(order):
        idx = order[i:i + bs]
        try:
            enc = tok([texts[k] for k in idx], return_tensors="pt", padding=True).to(model.device)
            logits = model(**enc).logits[:, -1].float()
            lp = torch.log_softmax(logits, -1)[:, ids].cpu().numpy()
            ntok = enc.attention_mask.sum(1).cpu().numpy()
            for j, k in enumerate(idx):
                out[k] = (lp[j], int(ntok[j]))
            i += bs
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            print("OOM -> batch", bs, flush=True)
    return out


def done_keys(path):
    if not os.path.exists(path):
        return set()
    d = pd.read_csv(path, usecols=["task", "cond"])
    return set(zip(d.task, d.cond))


def run_model(name, prec, plan):
    tag = name.split("/")[-1] + "_" + prec
    path = f"{OUT}/raw_{tag}.csv"
    todo = [(t, c) for t, c in plan if (t, c) not in done_keys(path)]
    if not todo:
        print(tag, "complete"); return
    t0 = time.time()
    tok, model = load(name, prec)
    pd.DataFrame(letter_check(tok, name)).to_csv(f"{OUT}/letters_{tag}.csv", index=False)
    bs = 16 if prec == "fp16" and "Phi" not in name else 4
    cache = {}                       # identical prompt text -> identical scores (deterministic forward pass)
    if os.path.exists(path):        # re-use scores already on disk
        prev = pd.read_csv(path)
        for r in prev.itertuples():
            if isinstance(getattr(r, "prompt_hash", None), str):
                cache[r.prompt_hash] = (np.array(json.loads(r.logprobs)), r.n_tokens)
    for task, cond in todo:
        items = build_items(task, cond)
        texts = [chat_text(tok, r["prompt"]) for r in items]
        hashes = [hashlib.md5(t.encode()).hexdigest() for t in texts]
        need = [k for k, h in enumerate(hashes) if h not in cache]
        if need:
            sc = score_texts(tok, model, [texts[k] for k in need], items[0]["n_opt"], bs)
            for k, s in zip(need, sc):
                cache[hashes[k]] = s
        rows = []
        for r, h in zip(items, hashes):
            lp, nt = cache[h]
            pred = int(np.argmax(lp))
            rows.append(dict(model=name, precision=prec, task=task, cond=cond, id=r["id"], gold=r["gold"],
                             pred=pred, correct=int(pred == r["gold"]), n_tokens=nt, prompt_hash=h,
                             logprobs=json.dumps([round(float(x), 4) for x in lp])))
        pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
        acc = np.mean([r["correct"] for r in rows])
        print(f"{tag:34s} {task:8s} {cond:14s} acc={acc:.3f} new={len(need):4d} t={time.time()-t0:6.0f}s",
              flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()


def fertility():
    path = f"{OUT}/fertility.csv"
    if os.path.exists(path):
        return
    texts = list(sib["text"]) + sorted(set(bele["flores_passage"]))
    names = ["openai-community/gpt2", "google-bert/bert-base-multilingual-cased", "FacebookAI/xlm-roberta-base",
             "google/mt5-base", "bigscience/bloom-560m"] + SMALL + BIG
    rows = []
    for name in names:
        tok = AutoTokenizer.from_pretrained(name)
        for c in ["LAT", "CYR", "LAT26", "MIX30_s0"]:
            tt = [render(t, c, j) for j, t in enumerate(texts)]
            ntok = sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in tt)
            nword = sum(len(t.split()) for t in tt)
            nchar = sum(len(t) for t in tt)
            rows.append(dict(tokenizer=name, cond=c, n_texts=len(tt), words=nword, chars=nchar, tokens=ntok,
                             fertility=ntok / nword))
    pd.DataFrame(rows).to_csv(path, index=False)
    print(pd.DataFrame(rows).pivot(index="tokenizer", columns="cond", values="fertility").round(3))


if __name__ == "__main__":
    env_record()
    fertility()
    both = lambda conds: [(t, c) for c in conds for t in ("sib200", "belebele")]
    if "1" in PHASES:      # core + transliterate-then-prompt, all models, identical items
        for m, p in RUNS:
            run_model(m, p, both(CORE + RQ4))
    if "2" in PHASES:      # quantization control: same small models in NF4
        for m, p in QUANT_CONTROL:
            run_model(m, p, both(CORE))
    # GPU budget on a free T4: the option-order control and the Belebele mixing curve use a subset of models
    # that spans the size range; every model gets the SIB-200 mixing curve with 3 seeds.
    SUBSET = [("Qwen/Qwen2.5-1.5B-Instruct", "fp16"), ("Qwen/Qwen2.5-3B-Instruct", "fp16"),
              ("Qwen/Qwen2.5-7B-Instruct", "nf4"), ("unsloth/Meta-Llama-3.1-8B-Instruct", "nf4")]
    if "3" in PHASES:      # option-order control (Belebele only)
        for m, p in SUBSET:
            run_model(m, p, [("belebele", c) for c in PERM])
    if "4" in PHASES:      # mixing-rate curve: SIB-200 with 3 seeds (all models), Belebele seed 0 (subset)
        for m, p in RUNS:
            run_model(m, p, [("sib200", c) for c in MIXC])
        for m, p in SUBSET[:1] + SUBSET[2:]:
            run_model(m, p, [("belebele", c) for c in MIXC if c.endswith("_s0")])
    print("ALL REQUESTED PHASES DONE")
