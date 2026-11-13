#extracting all frames of every SLAM clip to JPEG once so training never has to decode video

import argparse
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

short_side = 256   
jpeg_quality = 90


def extract(video_path, out_root):
    #saving every frame of one video as JPEG"""
    cv2.setNumThreads(1)  #
    out_dir = out_root / video_path.parent.name / video_path.stem 
    done = len(list(out_dir.glob("*.jpg"))) if out_dir.exists() else 0
    if done >= 30:
        return video_path.stem, done 
    out_dir.mkdir(parents=True, exist_ok=True)

    video = cv2.VideoCapture(str(video_path))
    n = 0
    while True:
        ok, frame = video.read() 
        if not ok:              
            break
        h, w = frame.shape[:2]
        scale = short_side / min(h, w)
        frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_dir / f"{n:03d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        n += 1
    video.release()
    return video_path.stem, n


if __name__ == "__main__":  
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips_root", required=True)   
    parser.add_argument("--out_root", required=True)     
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None) 
    args = parser.parse_args()
    out_root = Path(args.out_root)

    videos = sorted(Path(args.clips_root).glob("*/*.mp4"))[: args.limit]  
    with Pool(args.workers) as pool:  
        results = list(tqdm(pool.imap_unordered(partial(extract, out_root=out_root), videos),
                            total=len(videos)))

    log = pd.DataFrame(results, columns=["clip_id", "n_frames"]).sort_values("clip_id")
    out_root.mkdir(parents=True, exist_ok=True)
    log.to_csv(out_root / "extraction_log.csv", index=False)
    print("clips:", len(log))
    print(log["n_frames"].value_counts().sort_index())  