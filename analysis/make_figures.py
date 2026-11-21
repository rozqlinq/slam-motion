# Figures for report that were made from tables in results/tables (and GRU predictions for Fig 6)
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg") 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

tables = Path("results/tables")
out = Path("results/figures")
out.mkdir(parents=True, exist_ok=True)
classes = json.load(open("splits/classes.json"))

models = ["single_frame", "mean_pool", "gru", "gru_shuffled"]
names = {"single_frame": "Single frame", "mean_pool": "Mean pool", "gru": "GRU", "gru_shuffled": "GRU (shuffled)"}
colors = {"single_frame": "#2a78d6", "mean_pool": "#eb6834", "gru": "#1baf7a", "gru_shuffled": "#eda100"}  # one fixed colour per model

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5", "axes.axisbelow": True,
                     "savefig.bbox": "tight", "savefig.dpi": 300})
width = 5.5  


def save(fig, name):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    print("saved", out / f"{name}.pdf")

# fig 2: main results (E1)
main = pd.read_csv(tables / "e1_main.csv", header=[0, 1], index_col=0)
comp = pd.read_csv(tables / "e1_comparisons.csv")
comp = comp[comp["metric"] == "macro_f1"]

# fig 2a: macro-F1 of each model
fig, ax = plt.subplots(figsize=(1.85, 1.9))
for i, m in enumerate(models):
    ax.errorbar(main.loc[m, ("macro_f1", "mean")], i, xerr=main.loc[m, ("macro_f1", "std")],
                fmt="o", color=colors[m], markersize=6, capsize=3)
ax.set_yticks(range(len(models)), [names[m] for m in models])
ax.invert_yaxis()
ax.set_xlabel("Macro-F1 (mean ± std over 5 folds)")
save(fig, "fig2a_main")

# fig 2b: paired differences between models, with bootstrap CI
labels = [c.replace("single_frame", "Single frame").replace("mean_pool", "Mean pool")
           .replace("gru_shuffled", "GRU (shuffled)").replace("gru", "GRU").replace(" - ", " − ") for c in comp["comparison"]]
fig, ax = plt.subplots(figsize=(1.55, 1.9))
for i, (_, r) in enumerate(comp.iterrows()):
    ax.plot([r["ci_low"], r["ci_high"]], [i, i], color="#52514e", linewidth=2)
    ax.plot(r["pooled_diff"], i, "o", color="#0b0b0b", markersize=6)
    ax.annotate(f"{r['folds_positive']} folds", (r["ci_high"], i), xytext=(5, 0), textcoords="offset points",
                va="center", fontsize=7, color="#52514e")
ax.axvline(0, color="#0b0b0b", linewidth=0.8)
ax.set_xlim(right=comp["ci_high"].max() + 0.03)  # room for the "folds" labels
ax.set_yticks(range(len(labels)), labels)
ax.invert_yaxis()
ax.set_xlabel("Difference in macro-F1 (95% CI)")
save(fig, "fig2b_differences")

# fig 3: per-class F1 heatmap
per_class = pd.read_csv(tables / "e1_per_class.csv", index_col=0).loc[models, classes]
fig, ax = plt.subplots(figsize=(width, 1.7))
im = ax.imshow(per_class.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(len(models)):
    for j in range(len(classes)):
        v = per_class.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.6 else "#0b0b0b")
ax.set_xticks(range(len(classes)), classes, rotation=20, ha="right")
ax.set_yticks(range(len(models)), [names[m] for m in models])
ax.grid(False)
ax.spines[:].set_visible(False)
fig.colorbar(im, ax=ax, label="F1", fraction=0.03, pad=0.02)
save(fig, "fig3_per_class")

# fig 4: order probing 
probe = pd.read_csv(tables / "probe_summary.csv")
probe_models = ["gru", "gru_shuffled", "mean_pool"]
conditions = ["reversed", "shuffled", "repeated"]
cond_names = {"reversed": "Reversed", "shuffled": "Shuffled", "repeated": "Repeated\n(middle frame ×8)"}
fig, ax = plt.subplots(figsize=(width * 0.6, 2.0))
w = 0.26
for k, m in enumerate(probe_models):
    change = probe[probe["model"] == m].set_index("condition").loc[conditions, "change_vs_ordered"]
    x = np.arange(len(conditions)) + (k - 1) * w
    ax.bar(x, change, width=w - 0.04, color=colors[m], edgecolor=colors[m], linewidth=1.5, label=names[m], zorder=3)
ax.axhline(0, color="#0b0b0b", linewidth=0.6, zorder=2)
ax.set_xticks(range(len(conditions)), [cond_names[c] for c in conditions])
ax.set_ylabel("Change in macro-F1\n(vs. ordered frames)")
ax.legend(frameon=False, fontsize=7, loc="lower left")
save(fig, "fig4_probing")

# fig 5: leakage (E2vsE1) 
leak = pd.read_csv(tables / "e2_leakage.csv", header=[0, 1], index_col=[0, 1])
leak_models = ["single_frame", "mean_pool", "gru"]
splits = ["official", "video", "patient"]
split_names = {"official": "Official\n(per clip)", "video": "Video-level", "patient": "Patient-grouped\n(ours)"}
fig, ax = plt.subplots(figsize=(width * 0.6, 2.0))
for k, m in enumerate(leak_models):
    mean = [leak.loc[(m, s), ("macro_f1", "mean")] for s in splits]
    std = [leak.loc[(m, s), ("macro_f1", "std")] for s in splits]
    ax.bar(np.arange(len(splits)) + (k - 1) * w, mean, yerr=std, width=w - 0.03, color=colors[m],
           label=names[m], capsize=2, error_kw={"linewidth": 0.8})
ax.set_xticks(range(len(splits)), [split_names[s] for s in splits])
ax.set_ylim(0, 1)
ax.set_ylabel("Macro-F1")
ax.legend(frameon=False, fontsize=7, loc="upper right")
save(fig, "fig5_leakage")

# fig 6: confusion matrix of GRU 
files = Path("results/predictions").glob("gru_patient_*.csv")  # gru only, not gru_shuffled
pred = pd.concat([pd.read_csv(f) for f in files])
pred = pred[pred["condition"] == "ordered"]
K = len(classes)
conf = np.zeros((K, K))
np.add.at(conf, (pred["label"].values, pred["pred"].values), 1)
conf = 100 * conf / conf.sum(axis=1, keepdims=True)  # each row (true class) sums to 100%
fig, ax = plt.subplots(figsize=(3.2, 3.0))
ax.imshow(conf, cmap="Blues", vmin=0, vmax=100)
for i in range(K):
    for j in range(K):
        ax.text(j, i, f"{conf[i, j]:.0f}", ha="center", va="center", fontsize=7,
                color="white" if conf[i, j] > 60 else "#0b0b0b")
ax.set_xticks(range(K), classes, rotation=45, ha="right")
ax.set_yticks(range(K), classes)
ax.set_xlabel("Predicted class")
ax.set_ylabel("True class")
ax.grid(False)
ax.spines[:].set_visible(False)
save(fig, "fig6_confusion")