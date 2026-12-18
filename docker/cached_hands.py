"""Replay precomputed MediaPipe hand results (docker/hand_cache.py) and run an
upstream entry point (train_DDP.py or test_DDP.py) unchanged.

The data loaders call ``mp.solutions.hands.Hands(...)`` once per frame; this
module replaces that class with a lookup keyed by the SHA-1 of the frame's
pixels and falls back to the real MediaPipe class on a miss.  DataLoader
workers are forked after the patch, so they inherit it.

Usage: python docker/cached_hands.py <hands_v2.npz> <script.py> [script args...]
"""
import hashlib
import os
import runpy
import sys
from types import SimpleNamespace

import mediapipe as mp
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class CachedHands:
    index = {}          # digest -> row in landmarks
    landmarks = None    # (N, 21, 3) float32, one block shared by forked workers
    found = None        # (N,) bool
    misses = 0
    real = mp.solutions.hands.Hands

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def process(self, img):
        key = hashlib.sha1(np.ascontiguousarray(img).tobytes()).hexdigest()
        row = CachedHands.index.get(key)
        if row is None:
            CachedHands.misses += 1
            with CachedHands.real(**self.kwargs) as hands:
                return hands.process(img)
        if not CachedHands.found[row]:
            return SimpleNamespace(multi_hand_landmarks=None)
        marks = [SimpleNamespace(x=float(x), y=float(y), z=float(z)) for x, y, z in CachedHands.landmarks[row]]
        return SimpleNamespace(multi_hand_landmarks=[SimpleNamespace(landmark=marks)])


def main():
    cache_path, script = sys.argv[1], sys.argv[2]
    with np.load(cache_path) as data:
        CachedHands.index = {str(d): i for i, d in enumerate(data["digests"])}
        # landmarks were stored as float64 from MediaPipe's float32 values: lossless
        CachedHands.landmarks = data["landmarks"].astype(np.float32)
        CachedHands.found = data["found"]
    print(f"[cached_hands] {len(CachedHands.index)} cached frames", flush=True)
    mp.solutions.hands.Hands = CachedHands
    sys.path.insert(0, REPO)
    sys.argv = [script] + sys.argv[3:]
    runpy.run_path(os.path.join(REPO, script), run_name="__main__")


if __name__ == "__main__":
    main()
