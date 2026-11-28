#sensitivity analysis: models trained without patient 474 and tested on patient 474 only

import json
from pathlib import Path
import numpy as np
import pandas as pd

models = ["single_frame", "mean_pool", "gru", "gru_shuffled"]
comparisons = [("mean_pool", "single_frame"), ("gru", "mean_pool"), ("gru", "gru_shuffled")]
classes = json.load(open("splits/classes.json"))
K = len(classes)


def macro_f1(g, present):
    conf = np.zeros((K, K))
    np.add.at(conf, (g["label"].values, g["pred"].values), 1)
    denom = conf.sum(0) + conf.sum(1)
    f1 = np.divide(2 * np.diag(conf), denom, out=np.zeros(K), where=denom > 0)
    return f1[present].mean()


pred = pd.concat([pd.read_csv(f) for f in Path("results/predictions").glob("*_holdout474_s*.csv")])
pred = pred[pred["condition"] == "ordered"]
counts = np.bincount(pred.drop_duplicates("clip_id")["label"], minlength=K)
present = counts > 0
print("Patient 474 test clips per class:", dict(zip(classes, counts.tolist())))
print("runs per model:", pred.groupby("model")["run_id"].nunique().to_dict(), "(expect 5 each)\n")

# macro-F1 and accuracy of every run (one run is one model and seed)
rows = []
for (model, seed), g in pred.groupby(["model", "seed"]):
    rows.append({"model": model, "seed": seed, "macro_f1": macro_f1(g, present), "acc": (g["label"] == g["pred"]).mean()})
runs = pd.DataFrame(rows)
table = runs.groupby("model")[["macro_f1", "acc"]].agg(["mean", "std"]).loc[models].round(3)
print("Tested on patient 474 (mean and std over 5 seeds):")
print(table, "\n")

# paired differences: same seed, two models
f1 = runs.pivot(index="seed", columns="model", values="macro_f1")
print("Differences in macro-F1 (first model minus second):")
for a, b in comparisons:
    d = f1[a] - f1[b]
    print(f"  {a} - {b}: mean {d.mean():+.3f}, positive in {(d > 0).sum()}/{len(d)} seeds")

# order probing if it was run on these checkpoints
probe_files = list(Path("results/probes_holdout474").glob("*.csv"))
if probe_files:
    probes = pd.concat([pd.read_csv(f) for f in probe_files])
    rows = []
    for (model, seed, condition, perm), g in probes.groupby(["model", "seed", "condition", "perm"]):
        rows.append({"model": model, "seed": seed, "condition": condition, "macro_f1": macro_f1(g, present)})
    p = pd.DataFrame(rows).groupby(["model", "seed", "condition"])["macro_f1"].mean().unstack()  # 5 shuffles averaged
    for condition in ["reversed", "shuffled", "repeated"]:
        change = p[condition] - p["ordered"]
        table[("change_" + condition, "mean")] = change.groupby("model").mean().round(3)
    print("\nchange in macro-F1 under reordered test frames (mean over seeds):")
    print(table.filter(like="change").dropna())

table.to_csv("results/tables/holdout474.csv")
print("\nsaved results/tables/holdout474.csv")