# trains one model on one split
# keeps epoch with the best validation macro-F1 and saves test predictions
# overfit test: python -m src.train --model gru --split splits/patient_cv/fold0.json --overfit --epochs 30 --no_wandb
# run: python -m src.train --model gru --split splits/patient_cv/fold0.json --seed 0

import argparse
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data.dataset import SlamClips, load_split
from src.models.build import build_model, get_param_groups
from src.utils.metrics import compute_metrics

NUM_CLASSES = 7

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True,
                    choices=["single_frame", "mean_pool", "gru", "gru_shuffled"])
parser.add_argument("--split", required=True)   
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--data_root", default="/l/users/rozalina.alkeyeva/slam_data")
parser.add_argument("--ckpt_dir", default=f"/l/users/{os.environ.get('USER')}/slam_runs")
parser.add_argument("--T", type=int, default=8)  # frames per clip  
parser.add_argument("--epochs", type=int, default=15)  # chosen from the pilot (best epochs 3-13)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--lr_backbone", type=float, default=1e-4)
parser.add_argument("--lr_head", type=float, default=1e-3)
parser.add_argument("--weight_decay", type=float, default=1e-4)
parser.add_argument("--workers", type=int, default=8)
parser.add_argument("--freeze_backbone", action="store_true")
parser.add_argument("--overfit", action="store_true")  # check on 50 training clips
parser.add_argument("--no_wandb", action="store_true")
parser.add_argument("--tag", default="")
args = parser.parse_args()


split_path = Path(args.split)
if split_path.parent.name == "patient_cv":
    # splits/patient_cv/fold3.json -> split "patient", fold 3
    split_name = "patient"
    fold = int(split_path.stem.replace("fold", ""))
    run_tag = f"patient_f{fold}"
else:
    # splits/official.json, splits/video.json -> no fold
    split_name = split_path.stem
    fold = -1
    run_tag = split_name

run_id = f"{args.model}_{run_tag}_s{args.seed}" + (f"_{args.tag}" if args.tag else "") + ("_overfit" if args.overfit else "")
if args.overfit:
    run_id += "_overfit"

# skip runs that are already done  
pred_file = Path("results/predictions") / f"{run_id}.csv"
if pred_file.exists() and not args.overfit:
    print(f"{pred_file} already exists, skipping")
    raise SystemExit

random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)   

device = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = device == "cuda"  # mixed precision only on gpu

if args.model == "single_frame":
    T = 1
else:
    T = args.T

train_ids = load_split(args.split, "train")
val_ids = load_split(args.split, "val")
test_ids = load_split(args.split, "test")

if args.overfit:
    train_ids = random.Random(0).sample(train_ids, 50)
    val_ids = train_ids  # overfit test checks if model can memorise 50 clips, val acc = train acc, should reach 1.0

clips_csv = "splits/clips.csv"

# train = true -> augment + random frame in each segment 
train_set = SlamClips(train_ids, clips_csv, args.data_root, T=T, train=not args.overfit)
val_set = SlamClips(val_ids, clips_csv, args.data_root, T=T, train=False)
test_set = SlamClips(test_ids, clips_csv, args.data_root, T=T, train=False)

train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True,
                          num_workers=args.workers, pin_memory=True)
val_loader = DataLoader(val_set, batch_size=32, num_workers=args.workers, pin_memory=True)
test_loader = DataLoader(test_set, batch_size=32, num_workers=args.workers, pin_memory=True)

# model, loss, optimizer, lr schedule  
cfg = {"model": {
    "name": args.model,
    "num_classes": NUM_CLASSES,
    "dropout": 0.3,
    "gru_hidden": 256,
    "pretrained": True,
    "freeze_backbone": args.freeze_backbone}}

model = build_model(cfg).to(device)

# class weights w_c ~ 1 / n_c, rare classes count more in loss
counts = np.bincount(train_set.rows["label"], minlength=NUM_CLASSES)
weights = 1.0 / np.maximum(counts, 1)  # max(.., 1) -> never divide by 0
weights = weights / weights.mean()   
weights = torch.tensor(weights, dtype=torch.float32, device=device)
loss_fn = nn.CrossEntropyLoss(weight=weights)

param_groups = get_param_groups(model, args.lr_backbone, args.lr_head, args.weight_decay)
optimizer = torch.optim.AdamW(param_groups)

steps_per_epoch = len(train_loader)
total_steps = args.epochs * steps_per_epoch


def lr_factor(step):
    # multiplies both lrs: linear warmup in first epoch -> cosine decay to 0
    if step < steps_per_epoch:
        return (step + 1) / steps_per_epoch

    progress = (step - steps_per_epoch) / max(1, total_steps - steps_per_epoch)  # goes 0 -> 1
    return 0.5 * (1 + math.cos(math.pi * progress))


scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)


def predict(loader):
    # runs model on whole loader -> logits (N, 7), labels (N,), clip ids
    model.eval()
    all_logits, all_labels, all_ids = [], [], []

    with torch.no_grad():
        for frames, labels, clip_ids in loader:
            with torch.autocast(device, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(frames.to(device))
            all_logits.append(logits.float().cpu())
            all_labels.append(labels)
            all_ids.extend(clip_ids)

    return torch.cat(all_logits), torch.cat(all_labels), all_ids


# logging  
use_wandb = not args.no_wandb
if use_wandb:
    import wandb
    wandb.init(entity="dl-project-mbzuai", project="slam-motion", name=run_id, config=vars(args))

run_dir = Path(args.ckpt_dir) / run_id
run_dir.mkdir(parents=True, exist_ok=True)

print(f"run {run_id} | device {device} | "
      f"train {len(train_set)}, val {len(val_set)}, test {len(test_set)} clips")

# training loop  
best_f1 = -1.0
best_epoch = -1
start = time.time()

for epoch in range(1, args.epochs + 1):
    model.train()
    epoch_start = time.time()
    losses = []

    for frames, labels, _ in train_loader:
        frames = frames.to(device)
        labels = labels.to(device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=use_amp):  # faster, less memory
            loss = loss_fn(model(frames), labels)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # stops rare huge updates -> helps the GRU
        optimizer.step()
        scheduler.step()  # lr changes every step
        losses.append(loss.item())

    train_loss = np.mean(losses)

    # val: keep epoch with the best macro-F1
    logits, labels, _ = predict(val_loader)
    preds = logits.argmax(dim=1)
    m = compute_metrics(labels.numpy(), preds.numpy(), NUM_CLASSES)
    if m["macro_f1"] > best_f1:
        best_f1 = m["macro_f1"]
        best_epoch = epoch
        torch.save(model.state_dict(), run_dir / "best.pt")

    minutes = (time.time() - epoch_start) / 60
    print(f"epoch {epoch:2d} | loss {train_loss:.3f} | val acc {m['accuracy']:.3f} "
          f"macro-F1 {m['macro_f1']:.3f} | best {best_f1:.3f} (ep {best_epoch}) | {minutes:.1f} min")
    if use_wandb:
        wandb.log({"epoch": epoch, "train_loss": train_loss, "val_acc": m["accuracy"],
                   "val_macro_f1": m["macro_f1"],
                   "lr_head": optimizer.param_groups[1]["lr"]})  # group 1 = head

if device == "cuda":
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

if args.overfit:
    print("overfit test done: 'val acc' is accuracy on the 50 training clips (should be close to 1.0)")
    raise SystemExit

# test with the best epoch  
model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
logits, labels, clip_ids = predict(test_loader)
preds = logits.argmax(dim=1)
m = compute_metrics(labels.numpy(), preds.numpy(), NUM_CLASSES)

# save predictions  
clips = pd.read_csv(clips_csv, dtype={"patient_id": str}).set_index("clip_id")
pred = pd.DataFrame({
    "run_id": run_id,
    "model": args.model,
    "split": split_name,
    "fold": fold,
    "seed": args.seed,
    "condition": "ordered",
    "clip_id": clip_ids,
    "patient_id": clips.loc[clip_ids, "patient_id"].values,
    "label": labels.numpy(),
    "pred": preds.numpy()})
    
for k in range(NUM_CLASSES):
    pred[f"logit_{k}"] = logits[:, k].numpy()
pred_file.parent.mkdir(parents=True, exist_ok=True)
pred.to_csv(pred_file, index=False)

# one summary line per run  
summary = pd.DataFrame([{
    "run_id": run_id,
    "model": args.model,
    "split": split_name,
    "fold": fold,
    "seed": args.seed,
    "best_epoch": best_epoch,
    "val_macro_f1": round(best_f1, 4),
    "test_macro_f1": round(m["macro_f1"], 4),
    "test_acc": round(m["accuracy"], 4),
    "minutes": round((time.time() - start) / 60, 1)}])

runs_file = Path("results/runs.csv")
summary.to_csv(runs_file, mode="a", header=not runs_file.exists(), index=False)

print(f"TEST | acc {m['accuracy']:.3f} | macro-F1 {m['macro_f1']:.3f} | saved {pred_file}")
if use_wandb:
    wandb.log({"test_acc": m["accuracy"], "test_macro_f1": m["macro_f1"], "best_epoch": best_epoch})
    wandb.finish()