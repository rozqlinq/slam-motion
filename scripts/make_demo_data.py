#prepare demo_data/ for demo.py (run once on the cluster, from the repo root): python -m scripts.make_demo_data

import shutil
from pathlib import Path

import pandas as pd

from src.data.dataset import load_split

data_root = Path("/l/users/rozalina.alkeyeva/slam_data")
ckpt = Path("/l/users/rozalina.alkeyeva/slam_runs/gru_patient_f0_s0/best.pt")
out = Path("demo_data")

clips = pd.read_csv("splits/clips.csv", dtype={"patient_id": str}).set_index("clip_id")
test = clips.loc[load_split("splits/patient_cv/fold0.json", "test")]
test = test[test["n_genuine"] == 30]  # full clips only (no padding)

chosen = test.groupby("label").sample(n=1, random_state=0).sort_values("label")
for clip_id, row in chosen.iterrows():
    shutil.copytree(data_root / row["frame_dir"], out / row["frame_dir"], dirs_exist_ok=True)
    print(f"copied {clip_id:30s} {row['label_name']}")

chosen.reset_index()[["clip_id", "label_name"]].to_csv(out / "demo_clips.csv", index=False)
shutil.copy(ckpt, out / "gru_patient_f0_s0.pt")
print("copied checkpoint ->", out / "gru_patient_f0_s0.pt")