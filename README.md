# Does Motion Matter? Frame-Based vs. Temporal Models for Laparoscopic Action Recognition

AI7102 Introduction to Deep Learning (MBZUAI, Fall 2026), group project by
Rozalina Alkeyeva, Aizhar Kudenova and Assylay Tabyldy.

## What this project does

We test whether **order of frames** helps to recognise basic laparoscopic actions in short 1.2 s clips of the [SLAM dataset](https://doi.org/10.6084/m9.figshare.28104782.v3) (4,097 clips, 7 classes, 34 patients). Four models share ImageNet-pretrained ResNet-18 and the same training, and differ only in how they combine frames:

| Model | Input | Combines frames by | Can use order? |
|---|---|---|---|
| `single_frame` | middle frame | — | no |
| `mean_pool` | 8 frames | averaging frame features | no |
| `gru` | 8 frames | GRU reading them in order | yes |
| `gru_shuffled` | 8 frames | same GRU, trained on randomly shuffled frames | no (control) |

Experiments:
- **E1** – all four models on **patient-grouped 5-fold cross-validation**, 5 seeds each.
- **E2** – same models on dataset's **official per-clip split** and a **video-level split**, to measure leakage.
- **E3** – **order probing**: trained models tested again with reversed, shuffled or repeated frames.
- **Sensitivity** – all models trained on 32 CV patients and tested on **patient 474**, which CV always keeps in training.

Main findings (macro-F1 on unseen patients): eight frames beat one (0.578 vs 0.554, better in 5/5 folds), but frame order adds nothing (GRU 0.579, mean pooling 0.578, shuffled GRU 0.573), and shuffling GRU's test frames does not change its predictions. On official per-clip split the same models reach
0.94–0.97, because near-duplicate clips appear in both training and test data.

## Repository structure

```
demo.py                       demo: classify 7 sample clips with a trained GRU (runs on CPU)
demo_data/                    7 test clips (one per class, frames only)
                              + the GRU checkpoint used by demo.py
requirements.txt              Python packages with exact versions

src/
  data/
    extract_frames.py         decode every clip video once into JPEG frames
    build_index.py            build splits/clips.csv: one row per clip
    make_splits.py            patient-grouped 5-fold CV, official split, video-level split
    make_holdout474.py        sensitivity split: train on 32 CV patients, test on patient 474
    dataset.py                PyTorch Dataset: samples T frames per clip,
                              clip-consistent augmentation, frame re-ordering for probes
  models/
    backbone.py               ImageNet-pretrained ResNet-18 without its classification layer
    heads.py                  four models: SingleFrameModel, MeanPoolModel,
                              GRUModel+shuffled training
    build.py                  build model from config dict; parameter groups for optimiser
  utils/metrics.py            accuracy and macro-F1
  train.py                    train one model on one split with one seed;
                              saves the best checkpoint and test predictions
  probe_order.py              order probing (E3): re-test checkpoints with
                              reversed / shuffled / repeated frames

scripts/
  extract_frames.sbatch       Slurm job for frame extraction
  train.sbatch                Slurm job for one training run (arguments passed to src/train.py)
  probe.sbatch                Slurm job for order probing (arguments passed to src/probe_order.py)
  check_models.py             quick shape and parameter-count check of four models
  make_demo_data.py           copies demo clips and checkpoint into demo_data/ (already done)

analysis/
  analyze_e1.py               E1 tables: macro-F1, per-class F1, model comparisons
                              (folds+patient bootstrap)
  analyze_e2.py               E2 leakage table (official/video-level/patient CV)
  analyze_probes.py           E3 probing tables, incl. bootstrap test GRU vs shuffled-GRU control
  analyze_holdout.py          sensitivity analysis on patient 474
  make_figures.py             all report figures from results/tables

splits/                       clips.csv, classes.json and all split files (committed, so fixed)
results/
  predictions/                test predictions of every training run (one CSV per run)
  probes/                     predictions of E3 probing runs
  probes_holdout474/          predictions of probing runs on patient 474
  tables/                     result tables used in report
  figures/                    report figures (PDF + PNG)
  pilot/                      pilot runs used to fix the number of epochs and learning rate
  runs.csv                    one summary line per training run
```

## Setup

```bash
git clone <this repository> slam-motion
cd slam-motion
python -m venv .venv && source .venv/bin/activate      # or a conda environment
pip install -r requirements.txt
```
We used Python 3.x with package versions pinned in `requirements.txt` (PyTorch 2.11, torchvision 0.26). GPU is needed only for training and probing, demo and all analysis scripts run on a CPU.
All commands are run from the repository root.

## Quick demo (no dataset download, CPU, ~10 s)

```bash
python demo.py
```
It loads GRU trained on fold 0 (seed 0) and classifies 7 clips from test patients of that fold (one per class, chosen at random), first with normal frame order and then with shuffled frames. It prints true and predicted class for each clip and saves `demo_output.png` with 8 sampled frames of every clip.

## Dataset

1. Download SLAM from Figshare: <https://doi.org/10.6084/m9.figshare.28104782.v3>
   (Ye et al., *Scientific Data* 2025). Unpack it into a data folder, e.g. `DATA_ROOT=/path/to/slam_data`, so that it contains `clips/` (one folder per patient) and the CSV files of the official split (`train.csv`, `val.csv`, `test.csv`, `looped_clips.csv`).
2. Extract frames once (about 120k JPEGs):
   ```bash
   python -m src.data.extract_frames --clips_root $DATA_ROOT/clips --out_root $DATA_ROOT/frames
   ```
3. The clip index and all splits are already in `splits/`. To rebuild them:
   ```bash
   python -m src.data.build_index --data_root $DATA_ROOT
   python -m src.data.make_splits
   python -m src.data.make_holdout474
   ```

## Reproducing the experiments

Training uses one GPU, about 4–6 minutes and under 2 GB of memory per run. Every run fixes its random seed (`--seed`), saves the best checkpoint (by validation macro-F1) to `--ckpt_dir/<run_id>/best.pt` and test predictions to `results/predictions/<run_id>.csv`. Logging to Weights & Biases is on by default; add **`--no_wandb`** to turn it off.

```bash
# one run, e.g. the GRU on fold 0 with seed 0
python -m src.train --model gru --split splits/patient_cv/fold0.json --seed 0 \
       --data_root $DATA_ROOT --ckpt_dir checkpoints --no_wandb

# E1: 4 models x 5 folds x 5 seeds (on Slurm: one job per run)
for m in single_frame mean_pool gru gru_shuffled; do for f in 0 1 2 3 4; do for s in 0 1 2 3 4; do
  sbatch scripts/train.sbatch --model $m --split splits/patient_cv/fold$f.json --seed $s
done; done; done

# E2: official and video-level split, 5 seeds
for m in single_frame mean_pool gru; do for split in official video; do for s in 0 1 2 3 4; do
  sbatch scripts/train.sbatch --model $m --split splits/$split.json --seed $s
done; done; done

# Sensitivity: test on patient 474
for m in single_frame mean_pool gru gru_shuffled; do for s in 0 1 2 3 4; do
  sbatch scripts/train.sbatch --model $m --split splits/holdout474.json --seed $s
done; done

# E3: order probing of the E1 checkpoints, and of sensitivity checkpoints
sbatch scripts/probe.sbatch
sbatch scripts/probe.sbatch --split splits/holdout474.json --out_dir results/probes_holdout474
```
(`train.py` and `probe_order.py` also take `--data_root` and `--ckpt_dir`; their defaults point to our cluster folders.)

### Tables and figures (CPU only)

All predictions are committed, so every number and figure in report can be regenerated without training:
```bash
python -m analysis.analyze_e1          # results/tables/e1_*.csv
python -m analysis.analyze_e2          # results/tables/e2_leakage.csv
python -m analysis.analyze_probes      # results/tables/probe_*.csv
python -m analysis.analyze_holdout     # results/tables/holdout474.csv
python -m analysis.make_figures        # results/figures/
```

## Data and code sources

- **Dataset:** SLAM, Ye et al., "A comprehensive video dataset for surgical laparoscopic action analysis", *Scientific Data* 12, 2025; data at <https://doi.org/10.6084/m9.figshare.28104782.v3>.
  `demo_data/` contains frames of 7 clips from this dataset for demonstration only.
- **Pretrained weights:** ImageNet ResNet-18 from torchvision (He et al., CVPR 2016).
- **Existing code:** none. The authors' dataset code (github.com/yezizi1022/SLAM-Vivit_Cls) was not used.

## Use of AI tools

AI assistants were used as a supporting resource. They helped us clarify concepts, discuss methodological choices and evaluation metrics, interpret errors and suggest fixes. All code was implemented, run, tested and edited by the team, and every result in this repository comes from our own experiments. The research question, design decisions, experiments and interpretation of results are our own. AI suggestions were checked before being used.
