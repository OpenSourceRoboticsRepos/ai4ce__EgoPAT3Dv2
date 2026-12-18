"""Print the 10-stage prediction errors (cm) the way eval.py computes them.

eval.py imports open3d (only for its --vis option) and reports the overall
number only inside a figure legend, so this script repeats its arithmetic and
prints it: per clip, the per-frame 3D error is averaged in ten time bins
(0-10 %, ..., 90-100 % of the clip); bins are averaged over the clips of a
video, then over videos.  "Overall" is eval.py's weighted mean of the ten bins
(weights 2 -> 1, early stages weigh more); the plain mean is printed as well.

Usage: python docker/summarize.py <experiment/<model>/result>
"""
import os
import sys

import numpy as np


def read_pred(path):
    rows = []
    with open(path) as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) >= 3:
                rows.append([float(p) for p in parts[:3]])
    return np.array(rows)


def video_bins(video_dir):
    edges = np.around(np.arange(0, 1.1, 0.1), decimals=3)
    bins = [[] for _ in range(10)]
    for name in os.listdir(video_dir):
        if name.endswith("_gt.txt") or not name.endswith(".txt"):
            continue
        pred = read_pred(os.path.join(video_dir, name))
        gt = np.loadtxt(os.path.join(video_dir, name[:-4] + "_gt.txt")).reshape(-1, 3)
        dist = np.sqrt(((pred - gt) ** 2).sum(1))
        x = np.arange(len(pred)) / (len(pred) - 1)
        for b in range(10):
            sel = dist[(x >= edges[b]) & (x <= edges[b + 1])]
            if len(sel):
                bins[b].append(sel.mean())
    return np.array([np.mean(v) * 100 for v in bins]), sum(1 for n in os.listdir(video_dir) if n.endswith("_gt.txt"))


def main():
    root = sys.argv[1]
    weights = np.linspace(2, 1, 10)
    print("set                 videos clips  overall(w) mean  | " + " ".join(f"{10 * (i + 1):>5}%" for i in range(10)))
    for run in sorted(os.listdir(root)):
        rows, clips = [], 0
        for scene in sorted(os.listdir(os.path.join(root, run))):
            sdir = os.path.join(root, run, scene)
            if scene == "newfigure" or not os.path.isdir(sdir):
                continue
            for video in sorted(os.listdir(sdir)):
                vb, nc = video_bins(os.path.join(sdir, video))
                rows.append(vb)
                clips += nc
                print(f"  {run}/{video:<12} {nc:>5}  {np.sum(vb * weights) / weights.sum():7.2f} {vb.mean():6.2f} | "
                      + " ".join(f"{v:6.2f}" for v in vb))
        y = np.array(rows).mean(0)
        print(f"{run:<20} {len(rows):>6} {clips:>5}  {np.sum(y * weights) / weights.sum():7.2f} {y.mean():6.2f} | "
              + " ".join(f"{v:6.2f}" for v in y))
    return 0


if __name__ == "__main__":
    sys.exit(main())
