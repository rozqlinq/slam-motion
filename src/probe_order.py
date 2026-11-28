# order probing - test trained models again, with frames in diff order
#
# for every checkpoint we predict its test fold under 8 conditions:
#   ordered, reversed, repated, shuffled x5    

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import SlamClips, load_split
from src.models.build import build_model

NUM_CLASSES = 7

# perm only for shuffled, picks one of 5 random orders
CONDITIONS = [("ordered", -1), ("reversed", -1), ("repeated", -1)]

for k in range(5):
    CONDITIONS.append(("shuffled", k))

parser = argparse.ArgumentParser()
parser.add_argument("--models", nargs="+", default=["gru", "gru_shuffled", "mean_pool"])
parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
parser.add_argument("--ckpt_dir", default="/l/users/rozalina.alkeyeva/slam_runs")   
parser.add_argument("--data_root", default="/l/users/rozalina.alkeyeva/slam_data")
parser.add_argument("--out_dir", default="results/probes")
parser.add_argument("--split", default=None)  # one fixed split, e.g. splits/holdout474.json (default: the 5 CV folds)
parser.add_argument("--workers", type=int, default=8)
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = device == "cuda"  # same mixed precision as in train.py

out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
clips = pd.read_csv("splits/clips.csv", dtype={"patient_id": str}).set_index("clip_id")


def predict(model, loader):
    # predicted class for every clip in loader -> preds (N,), labels (N,), clip ids
    all_preds, all_labels, all_ids = [], [], []
    with torch.no_grad():
        for frames, labels, clip_ids in loader:
            with torch.autocast(device, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(frames.to(device))
            all_preds.append(logits.float().argmax(dim=1).cpu())
            all_labels.append(labels)
            all_ids.extend(clip_ids)

    return torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy(), all_ids


def probe_checkpoint(model_name, split_file, tag, fold, seed):
    run_id = f"{model_name}_{tag}_s{seed}"
    out_file = out_dir / f"{run_id}.csv"
    ckpt = Path(args.ckpt_dir) / run_id / "best.pt"

    if out_file.exists():
        print(f"{run_id}: already probed, skipping")
        return
    if not ckpt.exists():
        print(f"{run_id}: no checkpoint at {ckpt}, skipping")
        return

    # same architecture as in training, then load trained weights
    cfg = {"model": {
        "name": model_name,
        "num_classes": NUM_CLASSES,
        "dropout": 0.3,
        "gru_hidden": 256,
        "pretrained": False,
        "freeze_backbone": False}}

    model = build_model(cfg)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.to(device)
    model.eval()  # no dropout, and shuffled GRU doesn't shuffle by itself

    test_ids = load_split(split_file, "test")

    tables = []

    for condition, perm in CONDITIONS:
        # order_seed picks random order for "shuffled", seeds far -> 5 different orders
        order_seed = max(perm, 0) * 100_000
        test_set = SlamClips(test_ids, "splits/clips.csv", args.data_root, T=8, train=False,
                             order=condition, order_seed=order_seed)
        loader = DataLoader(test_set, batch_size=32, num_workers=args.workers, pin_memory=True)
        preds, labels, clip_ids = predict(model, loader)

        tables.append(pd.DataFrame({
            "run_id": run_id,
            "model": model_name,
            "split": "patient" if fold >= 0 else tag,
            "fold": fold,
            "seed": seed,
            "condition": condition,
            "perm": perm,
            "clip_id": clip_ids,
            "patient_id": clips.loc[clip_ids, "patient_id"].values,
            "label": labels,
            "pred": preds}))

    result = pd.concat(tables, ignore_index=True)
    result.to_csv(out_file, index=False)  # only predictions, no logits -> small files

    # accuracy per condition + how often prediction stays the same as "ordered"
    ordered = result[result["condition"] == "ordered"].set_index("clip_id")["pred"]
    report = []

    for condition in ["ordered", "reversed", "repeated", "shuffled"]:
        rows = result[result["condition"] == condition]
        acc = (rows["pred"] == rows["label"]).mean()
        same = (rows["pred"].values == ordered.loc[rows["clip_id"]].values).mean()
        report.append(f"{condition} acc {acc:.3f} same {same:.3f}")

    print(f"{run_id}: " + " | ".join(report))

    # ordered must give the same predictions as train.py  
    train_file = Path("results/predictions") / f"{run_id}.csv"
    
    if train_file.exists():
        saved = pd.read_csv(train_file)[["clip_id", "pred"]]
        probe = ordered.rename("probe_pred").reset_index()
        both = saved.merge(probe, on="clip_id")
        agree = (both["pred"] == both["probe_pred"]).mean()
        print(f"    check: ordered agrees with train.py predictions on {agree:.1%} "
              f"of {len(both)} clips (expect ~100%)")


# (split file, name in run_id, fold): the 5 patient CV folds, or one fixed split given with --split
if args.split:
    jobs = [(args.split, Path(args.split).stem, -1)]
else:
    jobs = [(f"splits/patient_cv/fold{fold}.json", f"patient_f{fold}", fold) for fold in args.folds]

for model_name in args.models:
    for split_file, tag, fold in jobs:
        for seed in args.seeds:
            probe_checkpoint(model_name, split_file, tag, fold, seed)
