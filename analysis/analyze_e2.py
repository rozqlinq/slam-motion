#comparing E2 results across different data splits
from pathlib import Path
import numpy as np
import pandas as pd

models = ["single_frame", "mean_pool", "gru"]
n_classes = 7
out = Path("results/tables")
out.mkdir(parents=True, exist_ok=True)

#loading predictions for E2
pred = pd.concat([pd.read_csv(f, dtype={"patient_id": str}) for f in Path("results/predictions").glob("*.csv")])
pred = pred[(pred["condition"] == "ordered") & pred["model"].isin(models)]

#calculating macro F1 and accuracy for each run
rows = []
for run_id, group in pred.groupby("run_id"):
    conf = np.zeros((n_classes, n_classes))
    np.add.at(conf, (group["label"].values, group["pred"].values), 1)
    denom = conf.sum(0) + conf.sum(1)
    f1 = np.divide(2 * np.diag(conf), denom, out=np.zeros(n_classes), where=denom > 0)
    rows.append({"model": group["model"].iloc[0], "split": group["split"].iloc[0], "fold": group["fold"].iloc[0],
                 "macro_f1": f1.mean(), "acc": (group["label"] == group["pred"]).mean()})
runs = pd.DataFrame(rows)
print("runs per split and model (expect 25 for patient, 5 for official and video):")
print(runs.groupby(["split", "model"]).size().unstack(), "\n")

#averaging seeds within each patient fold
patient = runs[runs["split"] == "patient"].groupby(["model", "fold"])[["macro_f1", "acc"]].mean().reset_index()
patient["split"] = "patient"
fixed = runs[runs["split"].isin(["official", "video"])]
both = pd.concat([patient, fixed])

table = both.groupby(["model", "split"])[["macro_f1", "acc"]].agg(["mean", "std"]).round(3)
table = table.reindex(pd.MultiIndex.from_product([models, ["official", "video", "patient"]]))
table.to_csv(out / "e2_leakage.csv")
print("Leakage table (std: over 5 seeds for official/video, over 5 folds for patient):")
print(table, "\n")

#checking how much scores increase with leakage
means = both.groupby(["model", "split"])["macro_f1"].mean().unstack().loc[models]
print("Macro-F1 above patient CV (inflation):")
print(pd.DataFrame({"official - patient": means["official"] - means["patient"],
                    "video - patient": means["video"] - means["patient"]}).round(3))
