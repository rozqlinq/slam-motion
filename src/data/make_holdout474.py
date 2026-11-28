#sensitivity split with test on patient 474, the patient that the 5-fold CV always keeps in training

import json
import numpy as np
import pandas as pd

holdout = "474"
val_frac = 0.15

clips = pd.read_csv("splits/clips.csv", dtype={"patient_id": str})
test = clips[clips["patient_id"] == holdout]
pool = clips[(clips["excluded"] == 0) & (clips["patient_id"] != holdout)]

clips_per_patient = pool["patient_id"].value_counts()
target = val_frac * len(pool)
rng = np.random.default_rng(0)
best = None
for _ in range(200):
    chosen, n = [], 0
    for p in rng.permutation(clips_per_patient.index):
        if n >= target:
            break
        chosen.append(p)
        n += clips_per_patient[p]
    min_class = np.bincount(pool[pool["patient_id"].isin(chosen)]["label"], minlength=7).min()
    score = (min(min_class, 10), -abs(n - target))
    if best is None or score > best[0]:
        best = (score, chosen)

val = pool[pool["patient_id"].isin(best[1])]
train = pool[~pool["patient_id"].isin(best[1])]
assert not set(train["patient_id"]) & set(val["patient_id"])
assert holdout not in set(train["patient_id"]) | set(val["patient_id"])

split = {"train": sorted(train["clip_id"]), "val": sorted(val["clip_id"]), "test": sorted(test["clip_id"]),
         "info": {"note": "sensitivity analysis: patient 474 held out as test set"}}
json.dump(split, open("splits/holdout474.json", "w"), indent=1)

classes = json.load(open("splits/classes.json"))
for name, part in [("train", train), ("val", val), ("test", test)]:
    counts = np.bincount(part["label"], minlength=len(classes))
    print(f"{name:5s} {part['patient_id'].nunique():2d} patients {len(part):5d} clips  "
          + "  ".join(f"{c}={k}" for c, k in zip(classes, counts)))