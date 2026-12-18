"""Precompute MediaPipe hand results for every frame in <data>/RGB_v2.hdf5.

The upstream data loader builds a fresh ``mp.solutions.hands.Hands`` object and
runs it on every 224x224 frame of every clip, in every epoch.  Because a fresh
object is created for each frame, the result only depends on the image, so it
can be computed once.  This script runs exactly that call on each stored frame
(in parallel processes) and saves the landmarks to <data>/hands_v2.npz, keyed
by the SHA-1 of the decoded pixels.  docker/cached_hands.py replays them at
training/test time; frames not in the cache fall back to real MediaPipe.

Usage: python docker/hand_cache.py <data_dir> [--procs 14]
"""
import argparse
import hashlib
import io
import os
import sys
from multiprocessing import Pool

import h5py
import mediapipe as mp
import numpy as np
from PIL import Image

H5 = None


def _init(path):
    global H5
    H5 = h5py.File(path, "r")


def run_one(key):
    img = np.array(Image.open(io.BytesIO(np.array(H5[key]))).resize((224, 224)))
    digest = hashlib.sha1(np.ascontiguousarray(img).tobytes()).hexdigest()
    with mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1,
                                  min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5) as hands:
        res = hands.process(img)
    if res.multi_hand_landmarks is None:
        return digest, None
    lms = [[(lm.x, lm.y, lm.z) for lm in hand.landmark] for hand in res.multi_hand_landmarks]
    return digest, np.asarray(lms, dtype=np.float64)  # max_num_hands=1: shape (1, 21, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--procs", type=int, default=14)
    args = ap.parse_args()
    path = os.path.join(args.data, "RGB_v2.hdf5")
    keys = []
    with h5py.File(path, "r") as f:
        f.visititems(lambda name, obj: keys.append(name) if isinstance(obj, h5py.Dataset) else None)
    print(f"[hands] {len(keys)} frames", flush=True)
    digests, lms, found = [], np.zeros((len(keys), 21, 3)), np.zeros(len(keys), dtype=bool)
    with Pool(args.procs, initializer=_init, initargs=(path,)) as pool:
        for i, (digest, lm) in enumerate(pool.imap_unordered(run_one, keys, chunksize=64)):
            digests.append(digest)
            if lm is not None:
                lms[i], found[i] = lm[0], True
            if (i + 1) % 5000 == 0:
                print(f"[hands] {i + 1}/{len(keys)}", flush=True)
    np.savez(os.path.join(args.data, "hands_v2.npz"), digests=np.array(digests), landmarks=lms, found=found)
    print(f"[hands] done: {len(keys)} frames, hand found in {int(found.sum())}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
