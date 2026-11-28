#demo: recognise surgical actions in few SLAM clips with our trained GRU model

#runs on normal laptop (CPU, about 10 seconds), needs only `pip install -r requirements.txt`, 
#no dataset download, no GPU and no W&B account: python demo.py

#demo_data/ contains 7 clips (one per action class) from test patients of fold 0, and GRU
#checkpoint trained on fold 0, seed 0, so model has never seen these patients

#for every clip demo
#1) samples 8 frames and predicts action (normal pipeline, as in evaluation)
#2) predicts again with 8 frames in random order (our order probe)
#it prints true vs predicted class for both and saves demo_output.png with frames of each clip

import json

import matplotlib
matplotlib.use("Agg")  # save figure to file, no window needed
import matplotlib.pyplot as plt
import pandas as pd
import torch

from src.data.dataset import mean, std, SlamClips
from src.models.build import build_model

torch.manual_seed(0)
classes = json.load(open("splits/classes.json"))
clip_ids = pd.read_csv("demo_data/demo_clips.csv")["clip_id"].tolist()

cfg = {"model": {"name": "gru", "num_classes": len(classes), "dropout": 0.3, "gru_hidden": 256,
                 "pretrained": False, "freeze_backbone": False}}
model = build_model(cfg)
model.load_state_dict(torch.load("demo_data/gru_patient_f0_s0.pt", map_location="cpu"))
model.eval()

results = {}
with torch.no_grad():
    for order in ["ordered", "shuffled"]:
        clips = SlamClips(clip_ids, "splits/clips.csv", "demo_data", T=8, train=False, order=order)
        for clip, label, clip_id in clips:
            probs = model(clip.unsqueeze(0)).softmax(dim=1)[0]  
            results.setdefault(clip_id, {"label": label, "frames": clip})[order] = probs

w = max(len(c) for c in results) + 2
print(f"{'clip':{w}s} {'true class':15s} {'predicted (ordered)':26s} {'predicted (shuffled)':26s}")
correct = 0
for clip_id, r in results.items():
    p, q = r["ordered"], r["shuffled"]
    ordered = f"{classes[p.argmax()]} ({p.max():.2f})"
    shuffled = f"{classes[q.argmax()]} ({q.max():.2f})"
    correct += int(p.argmax() == r["label"])
    print(f"{clip_id:{w}s} {classes[r['label']]:15s} {ordered:26s} {shuffled:26s}")
print(f"\n{correct}/{len(results)} clips correct. Shuffling frames changes prediction for "
      f"{sum(int(r['ordered'].argmax() != r['shuffled'].argmax()) for r in results.values())} clips.")

fig, axes = plt.subplots(len(results), 8, figsize=(10, 1.55 * len(results)))
mean, std = torch.tensor(mean).view(3, 1, 1), torch.tensor(std).view(3, 1, 1)
for row, (clip_id, r) in enumerate(results.items()):
    for t in range(8):
        image = (r["frames"][t] * std + mean).clamp(0, 1).permute(1, 2, 0) 
        axes[row, t].imshow(image)
        axes[row, t].axis("off")
    pred = r["ordered"].argmax()
    axes[row, 0].text(0, 1.06, f"true: {classes[r['label']]}  |  predicted: {classes[pred]} ({r['ordered'].max():.2f})",
                      transform=axes[row, 0].transAxes, fontsize=9, va="bottom",
                      color="green" if pred == r["label"] else "red")
fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.01, wspace=0.04, hspace=0.3)
fig.savefig("demo_output.png", dpi=120)
print("saved demo_output.png")