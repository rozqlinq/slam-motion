#analyzing E1 results with patient-grouped cross validation
import json
from pathlib import Path
import numpy as np
import pandas as pd

models = ["single_frame", "mean_pool", "gru", "gru_shuffled"]
comparisons = [("mean_pool", "single_frame"),
               ("gru", "mean_pool"),
               ("gru", "gru_shuffled"),
               ("gru", "single_frame")]
n_boot = 2000
classes = json.load(open("splits/classes.json"))
n_classes = len(classes)
out = Path("results/tables")
out.mkdir(parents=True, exist_ok=True)

def f1_from_confusion(conf):
    #calculating F1 for each class
    tp = np.diagonal(conf, axis1=-2, axis2=-1)
    denom = conf.sum(-1) + conf.sum(-2)
    return np.divide(2 * tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0)

def confusion(labels, preds):
    conf = np.zeros((n_classes, n_classes))
    np.add.at(conf, (labels, preds), 1)
    return conf

#loading E1 predictions
pred = pd.concat([pd.read_csv(f, dtype={"patient_id": str}) for f in Path("results/predictions").glob("*.csv")])
pred = pred[(pred["split"] == "patient") & (pred["condition"] == "ordered")]
runs_per_model = pred.groupby("model")["run_id"].nunique()
print("runs per model:", runs_per_model.to_dict(), "(expect 25 each)\n")

#calculating metrics for each run
rows = []
for run_id, group in pred.groupby("run_id"):
    f1 = f1_from_confusion(confusion(group["label"].values, group["pred"].values))
    row = {"model": group["model"].iloc[0], "fold": group["fold"].iloc[0], "seed": group["seed"].iloc[0],
           "macro_f1": f1.mean(), "acc": (group["label"] == group["pred"]).mean()}
    row.update(dict(zip(classes, f1)))
    rows.append(row)
runs = pd.DataFrame(rows)

#averaging seeds within each fold
per_fold = runs.groupby(["model", "fold"])[["macro_f1", "acc"] + classes].mean()

#saving main results and per-class F1
main = per_fold.groupby("model")[["macro_f1", "acc"]].agg(["mean", "std"]).loc[models].round(3)
main.to_csv(out / "e1_main.csv")
per_class = per_fold.groupby("model")[classes].mean().loc[models].round(3)
per_class.to_csv(out / "e1_per_class.csv")
print("Main results (mean and std over 5 folds, seeds averaged within each fold):")
print(main, "\n")
print("Per-class F1:")
print(per_class.T, "\n")

#sampling patients instead of clips to avoid treating clips from the same patient as independent
patients = sorted(pred["patient_id"].unique())
seeds = sorted(pred["seed"].unique())
conf_by_model = {}
for model in models:
    patient_conf = np.zeros((len(seeds), len(patients), n_classes, n_classes))
    for (seed, patient), group in pred[pred["model"] == model].groupby(["seed", "patient_id"]):
        patient_conf[seeds.index(seed), patients.index(patient)] = confusion(group["label"].values, group["pred"].values)
    conf_by_model[model] = patient_conf

rng = np.random.default_rng(0)
draws = rng.integers(0, len(patients), size=(n_boot, len(patients)))
weights = np.stack([np.bincount(d, minlength=len(patients)) for d in draws])


def boot_f1(model, weights):
    #calculating F1 for bootstrap samples
    conf = np.einsum("bp,spij->bsij", weights, conf_by_model[model])
    return f1_from_confusion(conf).mean(axis=1)

#comparing models using bootstrap confidence intervals and fold results
all_ones = np.ones((1, len(patients)))
rows = []
for model_a, model_b in comparisons:
    diff_boot = boot_f1(model_a, weights) - boot_f1(model_b, weights)
    diff_full = (boot_f1(model_a, all_ones) - boot_f1(model_b, all_ones))[0]
    fold_diff = per_fold.loc[model_a] - per_fold.loc[model_b]
    for name in ["macro_f1"] + classes:
        if name == "macro_f1":
            d_boot, d_full = diff_boot.mean(axis=1), diff_full.mean()
        else:
            i = classes.index(name)
            d_boot, d_full = diff_boot[:, i], diff_full[i]
        low, high = np.percentile(d_boot, [2.5, 97.5])
        folds_pos = int((fold_diff[name] > 0).sum())
        verdict = "better" if folds_pos >= 4 and low > 0 else ("worse" if folds_pos <= 1 and high < 0 else "no clear difference")
        rows.append({"comparison": f"{model_a} - {model_b}", "metric": name, "mean_fold_diff": fold_diff[name].mean(),
                     "folds_positive": f"{folds_pos}/5", "pooled_diff": d_full, "ci_low": low, "ci_high": high,
                     "verdict": verdict})
comp = pd.DataFrame(rows).round(3)
comp.to_csv(out / "e1_comparisons.csv", index=False)
print("Comparisons (first model minus second; 'better' = positive in >= 4/5 folds AND 95% CI above 0):")
print(comp.to_string(index=False))
