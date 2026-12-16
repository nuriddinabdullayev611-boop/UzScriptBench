import subprocess, sys
subprocess.run([sys.executable,'-m','pip','-q','install','-U','transformers','accelerate','datasets','sentencepiece','protobuf'],check=False)

# Optional: add an HF token as a Kaggle Secret named HF_TOKEN to use gated models (Llama, Gemma).
import os
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
except Exception:
    pass

MODELS = [
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "microsoft/Phi-3.5-mini-instruct",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    # gated (need HF_TOKEN + accepted licence):
    # "meta-llama/Llama-3.1-8B-Instruct", "google/gemma-2-9b-it",
]
TOKENIZERS_ONLY = ["openai-community/gpt2", "google-bert/bert-base-multilingual-cased",
                   "FacebookAI/xlm-roberta-base", "google/mt5-base", "bigscience/bloom-560m"]
N_BELEBELE = 300
CONDITIONS = ["LAT", "CYR", "LAT26", "MIX30"]

# ---- transliterator (UzScriptBench) ----
from uztranslit import convert, normalize_lat, mix

from datasets import load_dataset
import pandas as pd

sib = load_dataset("Davlan/sib200", "uzn_Latn", split="test")
bele = load_dataset("facebook/belebele", "uzn_Latn", split="test").select(range(N_BELEBELE))
SIB_LABELS = sorted(set(sib["category"]))
print(len(sib), len(bele), SIB_LABELS)

def render(text, cond, seed):
    if cond == "LAT":   return normalize_lat(text)
    if cond == "CYR":   return convert(text, "LAT", "CYR")
    if cond == "LAT26": return convert(text, "LAT", "LAT26")
    if cond == "MIX30": return mix(normalize_lat(text), ["LAT", "CYR", "LAT26"], 0.30, seed=seed)

LETTERS = "ABCDEFG"
items = []
for i, ex in enumerate(sib):
    opts = "\n".join(f"{LETTERS[k]}. {lab}" for k, lab in enumerate(SIB_LABELS))
    for c in CONDITIONS:
        items.append(dict(task="sib200", id=i, cond=c, n_opt=len(SIB_LABELS),
            gold=SIB_LABELS.index(ex["category"]),
            prompt=f"Classify the topic of the Uzbek sentence.\nSentence: {render(ex['text'], c, i)}\n{opts}\nAnswer with one letter.\nAnswer:"))
for i, ex in enumerate(bele):
    for c in CONDITIONS:
        o = [render(ex[f"mc_answer{k}"], c, i*10+k) for k in range(1, 5)]
        opts = "\n".join(f"{LETTERS[k]}. {o[k]}" for k in range(4))
        items.append(dict(task="belebele", id=i, cond=c, n_opt=4, gold=int(ex["correct_answer_num"]) - 1,
            prompt=f"Read the Uzbek passage and answer the question.\nPassage: {render(ex['flores_passage'], c, i)}\n"
                   f"Question: {render(ex['question'], c, i+5000)}\n{opts}\nAnswer with one letter.\nAnswer:"))
items = pd.DataFrame(items)
items.to_csv("uzscriptbench_items.csv", index=False)
print(items.groupby(['task','cond']).size().to_string())
print(items.prompt.iloc[1][:400])

# ---- tokenizer fertility (tokens per word) per script ----
from transformers import AutoTokenizer
texts = list(sib["text"]) + list(bele["flores_passage"])[:100]
rows = []
for name in TOKENIZERS_ONLY + MODELS:
    try:
        tok = AutoTokenizer.from_pretrained(name, token=os.environ.get("HF_TOKEN"))
    except Exception as e:
        print("skip", name, e); continue
    for c in CONDITIONS:
        tt = [render(t, c, j) for j, t in enumerate(texts)]
        ntok = sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in tt)
        nword = sum(len(t.split()) for t in tt)
        rows.append(dict(tokenizer=name, cond=c, fertility=ntok/nword, tokens=ntok, words=nword))
fert = pd.DataFrame(rows)
fert.to_csv("uzscriptbench_fertility.csv", index=False)
print(fert.pivot(index="tokenizer", columns="cond", values="fertility").round(3).to_string())

# ---- model evaluation: letter log-prob scoring ----
import torch, gc, time
from transformers import AutoModelForCausalLM

def letter_ids(tok, n):
    ids = []
    for L in LETTERS[:n]:
        cand = tok.encode(" " + L, add_special_tokens=False)
        ids.append(cand[-1])
    return ids

results = []
for name in MODELS:
    t0 = time.time()
    try:
        tok = AutoTokenizer.from_pretrained(name, token=os.environ.get("HF_TOKEN"))
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, device_map="auto",
                                                     token=os.environ.get("HF_TOKEN"))
    except Exception as e:
        print("skip", name, e); continue
    model.eval()
    for r in items.itertuples():
        msgs = [{"role": "user", "content": r.prompt}]
        try:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "The answer is"
        except Exception:
            text = r.prompt
        enc = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            logits = model(**enc).logits[0, -1].float()
        lp = torch.log_softmax(logits, -1)[letter_ids(tok, r.n_opt)]
        pred = int(lp.argmax())
        results.append(dict(model=name, task=r.task, id=r.id, cond=r.cond, gold=r.gold, pred=pred,
                            correct=int(pred == r.gold), conf=float(torch.softmax(lp, -1).max()),
                            n_tokens=int(enc.input_ids.shape[1])))
    print(name, "done in", round(time.time()-t0), "s")
    del model; gc.collect(); torch.cuda.empty_cache()
    pd.DataFrame(results).to_csv("uzscriptbench_results.csv", index=False)  # checkpoint after each model
res = pd.DataFrame(results)

# ---- summary: accuracy per condition and Script Shift Index ----
acc = res.groupby(["model","task","cond"]).correct.mean().unstack("cond")[CONDITIONS]
nopt = items.groupby("task").n_opt.first()
chance = acc.index.get_level_values("task").map(lambda t: 1 / nopt[t]).to_numpy()
# SSI = share of above-chance accuracy lost when moving from LAT to the target script
for c in ["CYR","LAT26","MIX30"]:
    acc[f"SSI_{c}"] = (acc["LAT"] - acc[c]) / (acc["LAT"] - chance)
acc.to_csv("uzscriptbench_summary.csv")
print(acc.round(3).to_string())

# ---- extra analysis: 95% bootstrap CI of accuracy drop vs LAT, paired by item; mean n_tokens ----
import numpy as np
rng = np.random.default_rng(0)
rows = []
for (m, t), d in res.groupby(["model", "task"]):
    piv = d.pivot_table(index="id", columns="cond", values="correct")
    ntok = d.groupby("cond").n_tokens.mean()
    for c in ["CYR", "LAT26", "MIX30"]:
        diff = (piv["LAT"] - piv[c]).to_numpy()
        boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
        rows.append(dict(model=m, task=t, cond=c, acc_LAT=piv["LAT"].mean(), acc_cond=piv[c].mean(),
                         drop_pp=100 * diff.mean(), ci_lo=100 * np.percentile(boots, 2.5),
                         ci_hi=100 * np.percentile(boots, 97.5), tok_ratio=ntok[c] / ntok["LAT"]))
ci = pd.DataFrame(rows)
ci.to_csv("uzscriptbench_ci.csv", index=False)
print("=== DROP vs LAT (pp, 95% CI) ===")
print(ci.round(3).to_string())
print("=== FERTILITY CSV ===")
print(fert.round(4).to_csv(index=False))
