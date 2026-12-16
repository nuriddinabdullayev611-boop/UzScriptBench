import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', '-q', 'install', '-U', 'bitsandbytes'], check=False)
import torch, gc, time, numpy as np, pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from datasets import load_dataset

# Stage 2: larger models (4-bit), full Belebele (900 items) + SIB-200 (204)
BIG = ["Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3-8B"]
bele_full = load_dataset("facebook/belebele", "uzn_Latn", split="test")
items2 = [r for r in items.to_dict("records") if r["task"] == "sib200"]
for i, ex in enumerate(bele_full):
    for c in CONDITIONS:
        o = [render(ex[f"mc_answer{k}"], c, i*10+k) for k in range(1, 5)]
        opts = "\n".join(f"{LETTERS[k]}. {o[k]}" for k in range(4))
        items2.append(dict(task="belebele", id=i, cond=c, n_opt=4, gold=int(ex["correct_answer_num"]) - 1,
            prompt=f"Read the Uzbek passage and answer the question.\nPassage: {render(ex['flores_passage'], c, i)}\n"
                   f"Question: {render(ex['question'], c, i+5000)}\n{opts}\nAnswer with one letter.\nAnswer:"))
items2 = pd.DataFrame(items2)
print(items2.groupby(["task", "cond"]).size().to_string())

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
res2 = []
for name in BIG:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb, device_map="auto")
    model.eval()
    for r in items2.itertuples():
        msgs = [{"role": "user", "content": r.prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False) + "The answer is"
        enc = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            logits = model(**enc).logits[0, -1].float()
        lp = torch.log_softmax(logits, -1)[letter_ids(tok, r.n_opt)]
        pred = int(lp.argmax())
        res2.append(dict(model=name, task=r.task, id=r.id, cond=r.cond, gold=r.gold, pred=pred,
                         correct=int(pred == r.gold), n_tokens=int(enc.input_ids.shape[1])))
    print(name, "done in", round(time.time() - t0), "s", flush=True)
    del model; gc.collect(); torch.cuda.empty_cache()
    pd.DataFrame(res2).to_csv("uzscriptbench_results_stage2.csv", index=False)

res2 = pd.DataFrame(res2)
rng = np.random.default_rng(0)
rows = []
for (m, t), d in res2.groupby(["model", "task"]):
    piv = d.pivot_table(index="id", columns="cond", values="correct")
    ntok = d.groupby("cond").n_tokens.mean()
    for c in ["CYR", "LAT26", "MIX30"]:
        diff = (piv["LAT"] - piv[c]).to_numpy()
        boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
        rows.append(dict(model=m.split("/")[-1][:14], task=t, cond=c, n=len(diff), acc_LAT=piv["LAT"].mean(),
                         acc_cond=piv[c].mean(), drop_pp=100*diff.mean(),
                         ci=f"{100*np.percentile(boots,2.5):.1f}..{100*np.percentile(boots,97.5):.1f}",
                         tok_ratio=ntok[c]/ntok["LAT"]))
ci2 = pd.DataFrame(rows).round(3)
ci2.to_csv("uzscriptbench_ci_stage2.csv", index=False)
from IPython.display import HTML, display
display(HTML('<div style="font-size:22px;font-family:monospace">' + ci2.to_html(index=False) + '</div>'))
