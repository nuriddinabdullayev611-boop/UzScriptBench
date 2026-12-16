"""Recreate Figure 1 (fertility) and Figure 2 (accuracy drop) from results/*.csv.
Usage: python code/make_figures.py   (needs pandas, matplotlib)"""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

f = pd.read_csv("results/fertility.csv").set_index("tokenizer")
f = f.loc[(f.CYR / f.LAT).sort_values().index]
fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=200)
cols = {"LAT": "#4C72B0", "LAT26": "#55A868", "MIX30": "#C9A227", "CYR": "#C44E52"}
names = {"LAT": "Latin (1995)", "LAT26": "Latin 2026", "MIX30": "Mixed (30%)", "CYR": "Cyrillic"}
y = np.arange(len(f))
for c, m in zip(["LAT", "LAT26", "MIX30", "CYR"], ["o", "s", "^", "D"]):
    ax.scatter(f[c], y, label=names[c], color=cols[c], marker=m, s=36, zorder=3)
ax.set_yticks(y); ax.set_yticklabels(f.index, fontsize=9)
ax.set_xlabel("Tokens per word (lower is cheaper)"); ax.legend(frameon=False, fontsize=8)
ax.set_title("Figure 1. Tokenizer fertility of the same Uzbek texts in four scripts", fontsize=10, loc="left")
plt.tight_layout(); plt.savefig("figure1_fertility.png")

a = pd.read_csv("results/accuracy_ci.csv"); b = pd.read_csv("results/accuracy_ci_stage2.csv")
b["model"] = b.model.str.replace(r"-Instruct \(4-bit\)| \(4-bit\)", "", regex=True)
d = pd.concat([a, b.drop(columns="n")])
order = ["SmolLM2-1.7B", "Qwen2.5-1.5B", "Qwen2.5-3B", "Phi-3.5-mini", "Qwen2.5-7B", "Qwen3-8B"]
fig, axes = plt.subplots(1, 2, figsize=(8, 4.1), dpi=200, sharey=True)
off = {"CYR": -0.22, "LAT26": 0, "MIX30": 0.22}
for ax, task in zip(axes, ["belebele", "sib200"]):
    for c in ["CYR", "LAT26", "MIX30"]:
        s = d[(d.task == task) & (d.cond == c)].set_index("model").loc[order]
        ax.errorbar(s.drop_pp, np.arange(len(order)) + off[c], xerr=[s.drop_pp - s.ci_lo, s.ci_hi - s.drop_pp],
                    fmt="o", ms=4, color=cols[c], capsize=2, label=names[c])
    ax.axvline(0, color="#555", lw=0.8); ax.axhspan(3.5, 5.5, color="#f2f2f2", zorder=0)
    ax.set_title(task, fontsize=9, loc="left"); ax.set_xlabel("Accuracy drop vs Latin 1995 (pp, 95% CI)", fontsize=8)
axes[0].set_yticks(range(len(order))); axes[0].set_yticklabels(order); axes[0].legend(frameon=False, fontsize=7)
plt.tight_layout(); plt.savefig("figure2_accuracy_drop.png")
print("saved figure1_fertility.png, figure2_accuracy_drop.png")
