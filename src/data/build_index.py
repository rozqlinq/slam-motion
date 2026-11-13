# building splits/clips.csv: one row per SLAM clip with everything later code needs"

import argparse
import json
from pathlib import Path
import pandas as pd

classes = ["AbdominalEntry", "UseClipper", "HookCut", "Needle", "PanoView", "LocPanoView", "Suction"]
excl_patient = "638"  # lung surgery which is not laparoscopic

parser = argparse.ArgumentParser()
parser.add_argument("--data_root", required=True) 
parser.add_argument("--out_dir", default="splits")
args = parser.parse_args()
root = Path(args.data_root)
out_dir = Path(args.out_dir)

# 1) turning official split files into one table, remembering which file each clip came from
tables = []
for split in ["train", "val", "test"]:
    t = pd.read_csv(root / f"{split}.csv")
    t["official_split"] = split
    tables.append(t)
df = pd.concat(tables, ignore_index=True)
df = df.rename(columns={"file_path": "rel_path", "label": "label_name"})

# 2) information from path like "058/Clip_P058_V001_C1_UseClipper_part1.mp4"
df["patient_id"] = df["rel_path"].str.split("/").str[0]  # "058" (folder name keeps leading zero and CSV's Patient column doesn't)
df["clip_id"] = df["rel_path"].str.split("/").str[1].str.replace(".mp4", "", regex=False)
name_parts = df["clip_id"].str.split("_")  # ["Clip", "P058", "V001", "C1", "UseClipper", "part1"]
df["video_id"] = df["patient_id"] + "_" + name_parts.str[2]  # "058_V001"
df["segment_id"] = df["video_id"] + "_" + name_parts.str[3]  # "058_V001_C1"

df["part"] = name_parts.str[5].str.replace("part", "").astype(int)  # 1
# file names split Suturing into NeedleIn and NeedleOut so CSV merges both into Needle
df["file_label"] = name_parts.str[4]
assert (df["file_label"].replace({"NeedleIn": "Needle", "NeedleOut": "Needle"}) == df["label_name"]).all(), \
    "label in file name differs from CSV label"

# 3) class number from fixed order (fails loudly if label isn't known)
df["label"] = df["label_name"].map(classes.index)

# 4) number of real (not looped) frames: from looped_clips.csv, otherwise 30
# loop_start_frame counts from 0 (checked on 8 clips), so it equals number of real frames
loops = pd.read_csv(root / "looped_clips.csv")
assert loops["loop_path"].isin(df["rel_path"]).all(), "a clip in looped_clips.csv was not found"
loop_start = df["rel_path"].map(loops.set_index("loop_path")["loop_start_frame"])
df["n_genuine"] = loop_start.fillna(30).astype(int)

# 5) artifact status: yes/no from authors' file and unchecked if clip isn't listed
# file covers only 622 clips, so not listed doesn't mean clean
art = pd.read_csv(root / "Artifacts_file.csv")
art.columns = art.columns.str.strip()
has_artifact = df["rel_path"].map(art.set_index("video id")["has artifact"].astype(str))
df["artifact_status"] = has_artifact.map({"True": "yes", "False": "no"}).fillna("unchecked")

# 6) exclusion flag and folder where extract_frames.py saved this clip's frames
df["excluded"] = (df["patient_id"] == excl_patient).astype(int)
df["frame_dir"] = "frames/" + df["patient_id"] + "/" + df["clip_id"]

# 7) saving clips.csv and classes.json
columns = ["clip_id", "rel_path", "patient_id", "video_id", "segment_id", "part", "label", "label_name", 
"n_genuine", "artifact_status", "official_split", "excluded", "frame_dir", "file_label"]
df = df.sort_values("rel_path")[columns]
out_dir.mkdir(exist_ok=True)
df.to_csv(out_dir / "clips.csv", index=False)
with open(out_dir / "classes.json", "w") as f:
    json.dump(classes, f, indent=2)

# 8) summary to compare with expected numbers
print("clips:", len(df), "(expect 4097)")
print("patients:", df["patient_id"].nunique(), "(expect 34)")
print(df["label_name"].value_counts(), "\n")
print(df["n_genuine"].value_counts().sort_index(), "\n")  
print(df["artifact_status"].value_counts(), "\n")        
print("excluded clips:", df["excluded"].sum(), "(expect 175)")