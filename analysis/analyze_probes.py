"""analyse order probing"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

models = ["gru", "gru_shuffled", "mean_pool"]
conditions = ["ordered", "reversed", "shuffled", "repeated"]
n_boot = 2000
classes = json.load(open("splits/classes.json"))
K = len(classes)
out = Path("results/tables")
out.mkdir(parents=True, exist_ok=True)

def f1_from_confusion(conf):
    tp = np.diagonal(conf, axis1=-2, axis2=-1)
    denom = conf.sum(-1) + conf.sum(-2)
    return np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0)


def confusion(labels, preds):
    conf = np.zeros((K, K))
    np.add.at(conf, (labels, preds), 1)
    return conf

# 1)load
probes = pd.concat([pd.read_csv(f, dtype={"patient_id": str}) for f in Path("results/probes").glob("*.csv")])
print("checkpoints probed per model:", probes.groupby("model")["run_id"].nunique().to_dict(), "(expect 25 each)\n")

# 2)metrics per checkpoint and condition
rows = []
for (run_id, condition, perm), g in probes.groupby(["run_id", "condition", "perm"]):
    f1 = f1_from_confusion(confusion(g["label"].values, g["pred"].values))
    row = {"model": g["model"].iloc[0], "fold": g["fold"].iloc[0], "seed": g["seed"].iloc[0],
           "condition": condition, "macro_f1": f1.mean()}
    row.update(dict(zip(classes, f1)))
    rows.append(row)
metrics = pd.DataFrame(rows)
cols = ["macro_f1"] + classes
per_run = metrics.groupby(["model", "fold", "seed", "condition"])[cols].mean()  # averages 5 perms

# share of clips whose prediction is same as with normal order
ordered_pred = probes[probes["condition"] == "ordered"].set_index(["run_id", "clip_id"])["pred"]
probes["same"] = probes.set_index(["run_id", "clip_id"]).index.map(ordered_pred).values == probes["pred"].values
same = probes.groupby(["model", "condition"])["same"].mean()

# 3)summary
per_fold = per_run.groupby(["model", "fold", "condition"]).mean()
rows = []
for model in models:
    ordered = per_fold.loc[model].xs("ordered", level="condition")["macro_f1"]
    for condition in conditions:
        values = per_fold.loc[model].xs(condition, level="condition")["macro_f1"]
        change = values - ordered
        rows.append({"model": model, "condition": condition, "macro_f1": values.mean(), "std_folds": values.std(),
                     "change_vs_ordered": change.mean(),
                     "folds_dropped": "-" if condition == "ordered" else f"{int((change < 0).sum())}/5",
                     "same_prediction": same.loc[(model, condition)]})
summary = pd.DataFrame(rows).round(3)
summary.to_csv(out / "probe_summary.csv", index=False)
print("Macro-F1 under each input condition (seeds averaged per fold; mean and std over 5 folds):")
print(summary.to_string(index=False), "\n")

#sanity check: mean-pool averages frames so order can't matter for it
mp = summary[(summary["model"] == "mean_pool") & summary["condition"].isin(["reversed", "shuffled"])]
print("CHECK mean_pool same_prediction for reversed/shuffled (expect ~1.000):", mp["same_prediction"].tolist(), "\n")

# 4)patient bootstrap of change
patients = sorted(probes["patient_id"].unique())
seeds = sorted(probes["seed"].unique())
rng = np.random.default_rng(0)
draws = rng.integers(0, len(patients), size=(n_boot, len(patients)))
W = np.stack([np.bincount(d, minlength=len(patients)) for d in draws]).astype(float)
W_all = np.ones((1, len(patients)))

conf = {}  # (model, condition) -> array (seeds, perms, patients, K, K)
for (model, condition), g in probes.groupby(["model", "condition"]):
    perms = sorted(g["perm"].unique())
    C = np.zeros((len(seeds), len(perms), len(patients), K, K))
    for (seed, perm, p), gp in g.groupby(["seed", "perm", "patient_id"]):
        C[seeds.index(seed), perms.index(perm), patients.index(p)] = confusion(gp["label"].values, gp["pred"].values)
    conf[(model, condition)] = C


def macro_f1(model, condition, weights):
    c = np.einsum("bp,sqpij->bsqij", weights, conf[(model, condition)])
    return f1_from_confusion(c).mean(axis=-1).mean(axis=(1, 2))

rows = []
for model in models:
    base_boot, base_all = macro_f1(model, "ordered", W), macro_f1(model, "ordered", W_all)[0]
    for condition in ["reversed", "shuffled", "repeated"]:
        d_boot = macro_f1(model, condition, W) - base_boot
        low, high = np.percentile(d_boot, [2.5, 97.5])
        rows.append({"model": model, "condition": condition,
                     "pooled_change": macro_f1(model, condition, W_all)[0] - base_all, "ci_low": low, "ci_high": high})

d = (macro_f1("gru", "shuffled", W) - macro_f1("gru", "ordered", W)) - \
    (macro_f1("gru_shuffled", "shuffled", W) - macro_f1("gru_shuffled", "ordered", W))
d_all = (macro_f1("gru", "shuffled", W_all) - macro_f1("gru", "ordered", W_all)) - \
        (macro_f1("gru_shuffled", "shuffled", W_all) - macro_f1("gru_shuffled", "ordered", W_all))
low, high = np.percentile(d, [2.5, 97.5])
rows.append({"model": "gru minus gru_shuffled", "condition": "shuffled", "pooled_change": d_all[0],
             "ci_low": low, "ci_high": high})
ci = pd.DataFrame(rows).round(3)
ci.to_csv(out / "probe_drop_ci.csv", index=False)
print("Change in macro-F1 vs ordered, 95% patient-bootstrap CI (negative = worse):")
print(ci.to_string(index=False), "\n")

# 5)per class: F1 change under shuffling
shuffled = per_fold.xs("shuffled", level="condition")[classes]
ordered = per_fold.xs("ordered", level="condition")[classes]
per_class = (shuffled - ordered).groupby("model").mean().loc[models].T.round(3)
per_class.to_csv(out / "probe_per_class.csv")
print("Per-class F1 change under shuffling (shuffled minus ordered, mean over folds):")
print(per_class)
