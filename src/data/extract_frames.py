"""Pre-extracting every frame of every SLAM clip to JPEG once so training never decodes video.
Output layout: out_root/<patient_folder>/<clip name without .mp4>/000.jpg, 001.jpg, ...
    out_root/extraction_log.csv 
"""

import argparse
import os
import shutil
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

EXPECTED_FRAMES = 30 

def parse_args() -> argparse.Namespace:
    """reading command-line arguments"""
    p = argparse.ArgumentParser(description="extracting SLAM clip frames to JPEG")
    p.add_argument("--clips_root", required=True, help="folder containing patient folders")
    p.add_argument("--out_root", required=True, help="where frame folders are written")
    p.add_argument("--short_side", type=int, default=256, help="target length of shorter image side (px)")
    p.add_argument("--quality", type=int, default=90, help="JPEG quality (0-100)")
    p.add_argument("--workers", type=int, default=8, help="number of parallel processes")
    p.add_argument("--limit", type=int, default=None, help="only processing first N clips (for testing)")
    return p.parse_args()


def init_worker() -> None:
    """runs once in every worker process when pool starts"""
    cv2.setNumThreads(1)


def resized_size(width: int, height: int, short_side: int) -> tuple[int, int]:
    """returning (new_width, new_height) so shorter side equals short_side, aspect ratio kept"""
    scale = short_side / min(width, height)  
    return int(round(width * scale)), int(round(height * scale)) 


def process_clip(clip_path: Path, clips_root: Path, out_root: Path,
                 short_side: int, quality: int) -> dict:
    """extracting all frames of one clip"""
    rel = clip_path.relative_to(clips_root)          
    patient_id = rel.parts[0]                         
    clip_id = clip_path.stem                          
    out_dir = out_root / patient_id / clip_id         
    tmp_dir = out_dir.with_name(out_dir.name + ".tmp")  

    row = {"clip_path": str(clip_path), "patient_id": patient_id, "clip_id": clip_id,
           "n_frames": None, "width": None, "height": None, "status": "error", "error": ""}

    cap = None
    try:
        cap = cv2.VideoCapture(str(clip_path))
        if not cap.isOpened():
            raise RuntimeError("cv2.VideoCapture could not open the file")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        row.update(width=width, height=height)

        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)

        if out_dir.is_dir():
            n_jpg = len(list(out_dir.glob("*.jpg")))
            if n_jpg == n_meta:
                row.update(n_frames=n_jpg, status="skipped")
                return row

        tmp_dir.mkdir(parents=True)  

        new_w, new_h = resized_size(width, height, short_side)
        jpeg_params = [cv2.IMWRITE_JPEG_QUALITY, quality]

        n_frames = 0
        while True:
            ok, frame = cap.read()  
            if not ok:             
                break
           
            frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(tmp_dir / f"{n_frames:03d}.jpg"), frame, jpeg_params):
                raise RuntimeError(f"cv2.imwrite failed on frame {n_frames}")
            n_frames += 1

        if n_frames == 0:
            raise RuntimeError("no frames could be decoded")

        if out_dir.exists():
            shutil.rmtree(out_dir)
        os.replace(tmp_dir, out_dir)  # rename only now, when every frame is on disk

        row.update(n_frames=n_frames, status="ok")
    except Exception as e:  # one bad clip must never stop the whole job
        row.update(status="error", error=f"{type(e).__name__}: {e}")
    finally:
        if cap is not None:
            cap.release()  # free the decoder
    return row


def main() -> None:
    args = parse_args()
    clips_root = Path(args.clips_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    clips = sorted(clips_root.rglob("*.mp4"))
    if args.limit is not None:
        clips = clips[: args.limit]
    print(f"Found {len(clips)} clips to process.")

    worker_fn = partial(process_clip, clips_root=clips_root, out_root=out_root,
                        short_side=args.short_side, quality=args.quality)

    rows = []
    with Pool(args.workers, initializer=init_worker) as pool:
        for row in tqdm(pool.imap_unordered(worker_fn, clips), total=len(clips), desc="clips"):
            rows.append(row)

    columns = ["clip_path", "patient_id", "clip_id", "n_frames", "width", "height", "status", "error"]
    log = pd.DataFrame(rows, columns=columns).sort_values("clip_path")
    log[["n_frames", "width", "height"]] = log[["n_frames", "width", "height"]].astype("Int64")
    log_path = out_root / "extraction_log.csv"
    log.to_csv(log_path, index=False)

    counts = log["status"].value_counts()
    known = log[log["n_frames"].notna()]
    n_odd = int((known["n_frames"] != EXPECTED_FRAMES).sum())
    print(f"ok:      {counts.get('ok', 0)}")
    print(f"skipped: {counts.get('skipped', 0)}")
    print(f"error:   {counts.get('error', 0)}")
    print(f"clips with a frame count other than {EXPECTED_FRAMES}: {n_odd}")
    print(f"log written to {log_path}")


if __name__ == "__main__":
    main()