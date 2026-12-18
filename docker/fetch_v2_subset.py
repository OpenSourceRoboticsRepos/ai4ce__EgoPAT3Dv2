"""Build the RGB HDF5 for the public EgoPAT3Dv2 additions (scenes 1-11) without
downloading the full ~560 GB of zips.

The Hugging Face dataset ai4ce/EgoPAT3Dv2 stores one ~11 GB zip per video
(colour 4K JPEGs, depth, point clouds).  The training/test code only reads the
colour frames that lie inside annotated clips, resized to 224x224
(data_utils/Dataset_RGBD_enhanced.py).  This script reads the zip central
directories over HTTP and fetches only those JPEG members with range requests,
resizes them exactly as the data loader does (PIL ``resize((224, 224))``) and
stores them losslessly as PNG in ``<out>/RGB_v2.hdf5`` under
``color/<scene>/<video>/<frame>``, the layout written by the dataset's
make_RGB_dataset.py.

It also writes ``<out>/annotation_v2.hdf5``: the official
annotation_transformation.hdf5 restricted to the v2 scenes (the original
EgoPAT3D scenes have no public RGB frames), with only a few validation videos
(validation is only used for the logged loss).

Usage: python docker/fetch_v2_subset.py <out_dir> [--val 1_4,4_4] [--workers 16]
"""
import argparse
import io
import os
import struct
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed

import h5py
import numpy as np
import requests
from PIL import Image
from remotezip import RemoteZip

BASE = "https://huggingface.co/datasets/ai4ce/EgoPAT3Dv2/resolve/main/"
SPLITS = ["annotrain", "annovalidate", "annotest", "annotest_unseen"]


def needed_frames(anno, split, scene, video):
    """Frame numbers read by EgoPAT3DDataset_Enhanced for this video and split."""
    frames = set()
    for line in np.asarray(anno[split][scene][video]):
        clips = []
        if line[5] > 0:
            clips.append((int(line[0]), int(line[1])))
        if line[8] > 0:
            clips.append((int(line[1]), int(line[2])))
        for start, end in clips:
            if split == "annotrain" and end - start > 25:
                continue  # training uses only clips of <= 25 frames
            frames.update(range(start + 1, end + 1))
    return frames


def write_annotation(src_path, dst_path, videos):
    with h5py.File(src_path, "r") as src, h5py.File(dst_path, "w") as dst:
        for split, vids in videos.items():
            for scene, video in vids:
                src.copy(src[f"{split}/{scene}/{video}"], dst.require_group(f"{split}/{scene}"), name=video)
                key = f"transformation/{scene}/{video}"
                if key not in dst:
                    src.copy(src[key], dst.require_group(f"transformation/{scene}"), name=video)


def fetch_member(url, info):
    # local header (30 bytes) + name + extra, then the compressed data
    start = info.header_offset
    end = start + 30 + len(info.filename.encode()) + 1024 + info.compress_size
    for attempt in range(5):
        try:
            r = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
            r.raise_for_status()
            blob = r.content
            name_len, extra_len = struct.unpack("<HH", blob[26:30])
            data = blob[30 + name_len + extra_len:30 + name_len + extra_len + info.compress_size]
            if len(data) != info.compress_size:
                raise IOError("short read")
            if info.compress_type == 8:
                data = zlib.decompress(data, -15)
            elif info.compress_type != 0:
                raise IOError(f"unsupported compression {info.compress_type}")
            return data
        except (requests.RequestException, IOError, struct.error, zlib.error):
            if attempt == 4:
                raise
    return None


def to_png(jpeg_bytes):
    img = Image.open(io.BytesIO(jpeg_bytes)).resize((224, 224))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--val", default="1_4,4_4", help="validation videos to keep")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    anno_path = os.path.join(args.out, "annotation_transformation.hdf5")
    if not os.path.exists(anno_path):
        with requests.get(BASE + "annotation_transformation.hdf5", stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(anno_path + ".part", "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        os.replace(anno_path + ".part", anno_path)

    keep_val = set(args.val.split(","))
    videos = {s: [] for s in SPLITS}
    frames = {}
    with h5py.File(anno_path, "r") as anno:
        for split in SPLITS:
            for scene in anno[split]:
                if not scene.isdigit():
                    continue  # original EgoPAT3D scenes: no public RGB frames
                for video in anno[split][scene]:
                    if split == "annovalidate" and video not in keep_val:
                        continue
                    videos[split].append((scene, video))
                    frames.setdefault((scene, video), set()).update(needed_frames(anno, split, scene, video))
    write_annotation(anno_path, os.path.join(args.out, "annotation_v2.hdf5"), videos)
    total = sum(len(v) for v in frames.values())
    print(f"[fetch] {len(frames)} videos, {total} frames needed", flush=True)

    out = h5py.File(os.path.join(args.out, "RGB_v2.hdf5"), "a")
    done = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for (scene, video), fr in sorted(frames.items()):
            grp = out.require_group(f"color/{scene}/{video}")
            todo = [n for n in sorted(fr) if str(n) not in grp]
            if not todo:
                done += len(fr)
                continue
            zurl = BASE + f"{scene}/{video.replace('_', '.')}.zip"
            with RemoteZip(zurl) as z:
                infos = {i.filename: i for i in z.infolist()}
            # resolve the CDN redirect once per video
            url = requests.head(zurl, allow_redirects=True, timeout=120).url
            futs = {pool.submit(lambda n=n: to_png(fetch_member(url, infos[f"color/{n}.jpg"]))): n for n in todo}
            for fut in as_completed(futs):
                grp.create_dataset(str(futs[fut]), data=np.asarray(fut.result()))
            out.flush()
            done += len(fr)
            print(f"[fetch] {scene}/{video}: {len(fr)} frames ({done}/{total})", flush=True)
    out.close()
    print("[fetch] done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
