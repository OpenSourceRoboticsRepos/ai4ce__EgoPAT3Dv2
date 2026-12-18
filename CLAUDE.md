# CLAUDE.md

## What this is

Code for "EgoPAT3Dv2: Predicting 3D Action Target from 2D Egocentric Vision for
Human-Robot Interaction" (ICRA 2024). From an egocentric RGB clip of a hand reaching
for an object, the model predicts, at every frame, the 3D position (camera frame, m)
where the hand will act. Model (`model/baseline.py`, `Baseline_RGB`): ImageNet
ConvNeXt-Tiny per frame + MLP on 21 MediaPipe hand landmarks, fused and fed to a
2-layer LSTM; heads output 5120-bin soft-argmax distributions for x, y, z, hand
u, v and normalised time. Loss `rgbloss` (`loss.py`): weighted TWR position loss
plus 0.1 x (hand-position loss + time loss). Test-time post-processing
(`test_DDP.py`) blends the projected prediction with the index-finger MediaPipe
landmark as hand motion slows down. Metric (`eval.py`): 3D error (cm) in ten
stages of each clip, plus a weighted "overall" (weights 2 -> 1).

## Layout

- `train_DDP.py`: DDP training (needs `torchrun`), `torch.compile`, Adam, StepLR(5, 0.7);
  checkpoints to `./experiment/<MODEL_NAME>/checkpoints/` every epoch.
- `test_DDP.py`: single-GPU test, writes per-clip prediction / `_gt` text files to
  `./experiment/<model>/result/<epoch tag>/<scene>/<video>/`.
- `eval.py`: aggregates the result folders into bar plots (imports open3d).
- `data_utils/Dataset_RGBD_enhanced.py`: v2 loader (RGB HDF5 `color/<scene>/<video>/<frame>`
  + `annotation_transformation.hdf5`); `Dataset_RGBD.py`: v1 loader (single HDF5 with
  `sequences/...`). Both run MediaPipe Hands on each 224x224 frame inside `__getitem__`.
- `configs/`: yacs defaults (`cfg_defaults.py`) + the paper's model config.
- Point-cloud baseline code (`Baseline`, `trainDataset`, PointConv utils) is from EgoPAT3D v1.

## Data

Hugging Face `ai4ce/EgoPAT3Dv2` (public, not gated): `annotation_transformation.hdf5`
(122 MB, all splits and odometry for v1 + v2 scenes) and one ~11 GB zip per v2 video
(4K colour JPEGs, depth, point clouds; ~560 GB in total, plus ~700 GB raw MKVs). The
v1 scenes (bathroomCabinet, nightstand, ...) are in `ai4ce/EgoPAT3Dv1`, which holds only
point clouds, so RGB training/testing on them is not possible from public data.

## Docker (OSRR replication)

`Dockerfile` (Python 3.11, torch 2.1.1+cu118, mediapipe 0.10.21). Default command:
`docker/smoke_test.py` (model forward/backward + MediaPipe, no data). Helpers in `docker/`:

- `fetch_v2_subset.py <data>`: HTTP range requests on the zips; fetches only the frames
  inside annotated clips of the v2 train / 2 validation / seen-test / unseen-test videos,
  resized to 224x224 (as the loader does) and stored as PNG in `RGB_v2.hdf5`; writes
  `annotation_v2.hdf5` restricted to those videos.
- `hand_cache.py <data>`: runs the loader's exact MediaPipe call once per frame ->
  `hands_v2.npz`; `cached_hands.py` replays it inside the unchanged upstream scripts.
- `train_eval.sh <data>`: `torchrun train_DDP.py`, then `test_DDP.py` on seen and unseen
  v2 test videos, then `summarize.py` (eval.py's arithmetic, printed).

```
docker build -t osrr/ai4ce__egopat3dv2:demo .
docker run --rm --gpus all osrr/ai4ce__egopat3dv2:demo
docker run --rm --gpus all -v <data>:/data osrr/ai4ce__egopat3dv2:demo python docker/fetch_v2_subset.py /data
docker run --rm --gpus all -v <data>:/data osrr/ai4ce__egopat3dv2:demo python docker/hand_cache.py /data
docker run --rm --gpus all --shm-size=8g -v <data>:/data osrr/ai4ce__egopat3dv2:demo bash docker/train_eval.sh /data
```

GPU required (loss helpers call `.cuda()`); no CPU path.
