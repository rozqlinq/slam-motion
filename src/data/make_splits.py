#making all data splits from splits/clips.csv

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

out = Path("splits")
train_always = "474"     
num_folds = 5
min_test_perclass= 5   
val_frac = 0.15          

clips = pd.read_csv(out / "clips.csv", dtype={"patient_id": str})
classes = json.load(open(out / "classes.json"))


def save(name, train, val, test, info):
    #writing one split file with sorted clip_id lists
    path = out / name
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"train": sorted(train["clip_id"]), "val": sorted(val["clip_id"]),
            "test": sorted(test["clip_id"]), "info": info}
    json.dump(data, open(path, "w"), indent=1)


# 1) patient-grouped 5-fold CV (main protocol)

pool = clips[(clips["excluded"] == 0) & (clips["patient_id"] != train_always)].reset_index(drop=True)
always = clips[clips["patient_id"] == train_always]

best_seed, best_std = None, None
for seed in range(1000):
    skf = StratifiedGroupKFold(n_splits=num_folds, shuffle=True, random_state=seed)
    test_folds = [test_idx for _, test_idx in skf.split(pool, pool["label"], pool["patient_id"])]
    valid = all(np.bincount(pool["label"].values[f], minlength=7).min() >= min_test_perclass for f in test_folds)
    size_std = np.std([len(f) for f in test_folds])
    if valid and (best_std is None or size_std < best_std):
        best_seed, best_std = seed, size_std
assert best_seed is not None, "no valid seed found - lower min_test_perclass"

skf = StratifiedGroupKFold(n_splits=num_folds, shuffle=True, random_state=best_seed)
all_test_ids = []
for fold, (rest_idx, test_idx) in enumerate(skf.split(pool, pool["label"], pool["patient_id"])):
    test = pool.iloc[test_idx]
    rest = pool.iloc[rest_idx]  

    clips_per_patient = rest["patient_id"].value_counts()
    target = val_frac * (len(rest) + len(always))
    rng = np.random.default_rng(fold)
    best = None
    for _ in range(200):
        chosen, n = [], 0
        for p in rng.permutation(clips_per_patient.index):
            if n >= target:
                break
            chosen.append(p)
            n += clips_per_patient[p]
        min_class = np.bincount(rest[rest["patient_id"].isin(chosen)]["label"], minlength=7).min()
        score = (min(min_class, 10), -abs(n - target))
        if best is None or score > best[0]:
            best = (score, chosen)

    val = rest[rest["patient_id"].isin(best[1])]
    train = pd.concat([rest[~rest["patient_id"].isin(best[1])], always])

    assert not set(train["patient_id"]) & set(val["patient_id"])
    assert not set(train["patient_id"]) & set(test["patient_id"])
    assert not set(val["patient_id"]) & set(test["patient_id"])

    save(f"patient_cv/fold{fold}.json", train, val, test, {"cv_seed": best_seed, "fold": fold})
    all_test_ids += list(test["clip_id"])

assert sorted(all_test_ids) == sorted(pool["clip_id"])

# 2) official split 
save("official.json",
     clips[clips["official_split"] == "train"],
     clips[clips["official_split"] == "val"],
     clips[clips["official_split"] == "test"],
     {"note": "official per-clip split, all clips incl. excluded patient"})

# 3) video-level split 
for seed in range(100):
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    rest_idx, test_idx = next(gss.split(clips, groups=clips["video_id"]))
    rest, test = clips.iloc[rest_idx], clips.iloc[test_idx]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=seed)
    train_idx, val_idx = next(gss.split(rest, groups=rest["video_id"]))
    train, val = rest.iloc[train_idx], rest.iloc[val_idx]
    if val["label"].nunique() == 7 and test["label"].nunique() == 7:
        break
assert not set(train["video_id"]) & set(test["video_id"])
assert not set(train["video_id"]) & set(val["video_id"])
assert not set(val["video_id"]) & set(test["video_id"])
save("video.json", train, val, test, {"seed": seed})

# summary table
rows = []
for f in sorted(out.glob("**/*.json")):
    if f.name == "classes.json":
        continue
    split = json.load(open(f))
    for part in ["train", "val", "test"]:
        sub = clips[clips["clip_id"].isin(split[part])]
        row = {"split": str(f.relative_to(out)), "part": part,
               "patients": sub["patient_id"].nunique(), "clips": len(sub)}
        for i, name in enumerate(classes):
            row[name] = int((sub["label"] == i).sum())
        rows.append(row)
summary = pd.DataFrame(rows)
summary.to_csv(out / "split_summary.csv", index=False)

print("CV seed:", best_seed)
print(summary.to_string(index=False))