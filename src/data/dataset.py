#loading T frames of SLAM clip from extracted JPEGs

import argparse
import json

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2

mean = [0.485, 0.456, 0.406]  
std = [0.229, 0.224, 0.225]


def load_split(split_file, part):
    #list of clip_ids of one part (train, val or test) of split JSON file"""
    with open(split_file) as f:
        return json.load(f)[part]


def frame_indices(n_genuine, T, train):
    #which frames to use
    if T == 1:
        return [n_genuine // 2]
    edges = np.linspace(0, n_genuine, T + 1)  
    indices = []
    for start, end in zip(edges[:-1], edges[1:]):
        lo, hi = int(start), max(int(start) + 1, int(end)) 
        if train:
            indices.append(int(torch.randint(lo, hi, (1,)))) 
        else:
            indices.append((lo + hi - 1) // 2)
    return indices


def reorder(indices, order, seed):
    #changing frame order for probing experiments
    if order == "reversed":
        return indices[::-1]
    if order == "repeated":
        return [indices[len(indices) // 2]] * len(indices) 
    if order == "shuffled":
        rng = np.random.default_rng(seed) 
        return [indices[i] for i in rng.permutation(len(indices))]
    return indices


class SlamClips(Dataset):
    def __init__(self, clip_ids, clips_csv, data_root, T=8, train=False, order="ordered", order_seed=0):
        table = pd.read_csv(clips_csv, dtype={"patient_id": str}).set_index("clip_id")
        self.rows = table.loc[clip_ids].reset_index() 
        self.data_root = data_root
        self.T, self.train, self.order, self.order_seed = T, train, order, order_seed
        if train:
            self.transform = v2.Compose([
                v2.RandomResizedCrop(224, scale=(0.7, 1.0), antialias=True),
                v2.RandomHorizontalFlip(),
                v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                v2.ToDtype(torch.float32, scale=True),  
                v2.Normalize(mean, std)])
        else:
            #evaluation
            self.transform = v2.Compose([
                v2.Resize(224, antialias=True),
                v2.CenterCrop(224),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean, std)])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows.iloc[i]
        idx = frame_indices(int(row["n_genuine"]), self.T, self.train)
        idx = reorder(idx, self.order, self.order_seed + i)
        frames = [v2.functional.pil_to_tensor(Image.open(f"{self.data_root}/{row['frame_dir']}/{k:03d}.jpg").convert("RGB"))
                  for k in idx]                              
        clip = tv_tensors.Video(torch.stack(frames))         
        clip = self.transform(clip)                          
        return clip.as_subclass(torch.Tensor), int(row["label"]), row["clip_id"]


if __name__ == "__main__":
    # self-test
    from torch.utils.data import DataLoader
    from torchvision.utils import save_image

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    args = parser.parse_args()

    ids = load_split("splits/patient_cv/fold0.json", "train")
    for T in [8, 1]:
        ds = SlamClips(ids, "splits/clips.csv", args.data_root, T=T, train=True)
        frames, labels, clip_ids = next(iter(DataLoader(ds, batch_size=4, shuffle=True)))
        print(f"T={T}: frames {tuple(frames.shape)}, labels {labels.tolist()}, first clip {clip_ids[0]}")

    ds = SlamClips(ids, "splits/clips.csv", args.data_root, T=8, train=True)
    clip, label, clip_id = ds[0]
    clip = clip * torch.tensor(std).view(1, 3, 1, 1) + torch.tensor(mean).view(1, 3, 1, 1) 
    save_image(clip, "dataset_check.png", nrow=8)
    print("training clips in fold 0:", len(ds))
    print("saved dataset_check.png:", clip_id, "label", label)
    print("frame indices, train:", frame_indices(16, 8, True), " eval:", frame_indices(16, 8, False))