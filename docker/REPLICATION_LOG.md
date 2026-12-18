---
venue: ICRA
year: 2024
repo: ai4ce__EgoPAT3Dv2
url: https://github.com/ai4ce/EgoPAT3Dv2
commit: a24b3a5
paper: "EgoPAT3Dv2: Predicting 3D Action Target from 2D Egocentric Vision for Human-Robot Interaction"
languages: Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/smoke_test.py, docker/fetch_v2_subset.py, docker/hand_cache.py, docker/cached_hands.py, docker/train_eval.sh, docker/summarize.py, docker/results/
base_image: python:3.11-slim
gpu_required: "yes"
data: downloaded EgoPAT3Dv2 (Hugging Face) v2 scenes, only frames inside annotated clips via HTTP range requests (~36 GB transferred, 4 GB HDF5)
demo: smoke test (model forward/backward + MediaPipe); full pipeline trains EgoPAT3Dv2 (ConvNeXt-T + hand + L_Hand + L_Time) on the public v2 scenes and tests on v2 seen/unseen videos
run_command: docker build -t osrr/ai4ce__egopat3dv2:demo . && docker run --rm --gpus all osrr/ai4ce__egopat3dv2:demo
result: partial
result_detail: "Trained 15 epochs, batch 2 on v2-only public data (1674 clips): overall error 19.84 cm seen (6 videos, 764 clips) / 21.85 cm unseen (4 videos, 398 clips) vs paper T2 D2 15.2 / 17.6 cm; seen < unseen ordering and early-to-late error decrease reproduced"
fixes: mediapipe 0.10.8 removed from PyPI, use 0.10.21; add missing scikit-learn; fetch only needed frames from 11 GB zips by range requests; filtered annotation file (EgoPAT3D v1 scenes have no public RGB); MediaPipe results precomputed once and replayed; dataloader workers 3 and one Inductor compile thread (first run OOM-killed at 20 GB)
image_size: 6.7 GB
build_minutes: 12
work_minutes: 150
date: "2026-12-18"
---

## Summary

EgoPAT3Dv2 predicts, at every frame of an egocentric RGB clip, the 3D point where
the hand will act. The model combines a ConvNeXt-Tiny backbone, MediaPipe hand
landmarks and an LSTM. It is trained with a position loss plus hand-position and
time losses, and post-processes its predictions with the hand trajectory. No trained
weights are released, so I retrained the paper's model (`configs/cn_t_post_hand_newloss_1_d1_seen.yaml`,
switched to the enhanced v2 data loader) on the public part of the dataset.

The original EgoPAT3D (v1) scenes are published only as point clouds (`ai4ce/EgoPAT3Dv1`),
so the paper's T1 and D1 settings and the v1 half of T2/D2 cannot be rebuilt from public
data. I trained on the 27 v2 training videos and tested on the 6 seen and 4 unseen v2
test videos. Schedule: 15 epochs at batch 2 on one RTX 3080 Laptop (16 GB), about 4 h.
The paper used 30 epochs at batch 32 on 4 RTX 8000 GPUs, with a training set that
also included v1.

Result at epoch 15 (weighted overall, the same metric as the paper's "Ovr."):
- seen: **19.84 cm** (paper T2 D2 seen: 15.2);
- unseen: **21.85 cm** (paper T2 D2 unseen: 17.6).

What was reproduced:
- the pipeline runs end to end with the upstream training, test and metric code;
- the error falls from the early stages (~27 cm) to the late stages (~12.5 cm seen);
- unseen is worse than seen, as in the paper.

What was not: the absolute errors are about 4.5 cm higher, consistent with the smaller
training set and the much shorter and smaller-batch schedule. Result: partial.

## Repository

- `train_DDP.py`: DDP training with `torch.compile`, Adam (lr 1e-4, weight decay 1e-5)
  and StepLR(5, 0.7).
- `test_DDP.py`: single-GPU test with the hand-based post-processing. Writes per-clip
  prediction and ground-truth files.
- `eval.py`: ten-stage error plots. It imports open3d, and its overall number appears
  only in a figure legend.
- `data_utils/Dataset_RGBD_enhanced.py`: the v2 loader. It runs MediaPipe Hands on every
  224x224 frame inside `__getitem__`.
- Point-cloud baselines from EgoPAT3D are included but not used here.
- No Dockerfile and no weights. The README points to the Hugging Face dataset
  `ai4ce/EgoPAT3Dv2`.

## Steps

1. **Dataset size.** The Hugging Face listing is 1.29 TB: one 10–16 GB zip per v2 video
   (4K colour JPEGs, depth, point clouds, about 560 GB in total) plus about 700 GB of raw
   MKVs, plus `annotation_transformation.hdf5` (122 MB). The annotation file covers
   splits for both v1 scenes (bathroomCabinet, nightstand, ...) and v2 scenes (1–11).
   `ai4ce/EgoPAT3Dv1` (64 GB) holds only point clouds and odometry, so RGB for v1 is not
   public.
2. **Subset.** The loader only reads colour frames inside annotated clips, resized to
   224x224, and training keeps clips of at most 25 frames. Over the v2 training videos,
   2 validation videos (1_4, 4_4), 6 seen test videos and 4 unseen test videos, that is
   64,037 frames.
   - `docker/fetch_v2_subset.py` reads each zip's central directory over HTTP (remotezip)
     and fetches only those JPEG members with range requests: ~0.56 MB each, ~36 GB
     transferred in total.
   - It resizes each frame exactly as the loader does (`PIL resize((224,224))`) and stores
     it losslessly as PNG in `RGB_v2.hdf5`, using the layout of the dataset's
     `make_RGB_dataset.py` (`color/<scene>/<video>/<frame>`). The file is 4.0 GB.
   - It also writes `annotation_v2.hdf5`, restricted to those videos. The upstream loader
     then reads the frames unchanged, because resizing a frame that is already 224x224
     does nothing.
3. **Docker image.** Python 3.11 with torch 2.1.1+cu118, as in the README.
   - The first build failed: `No matching distribution found for mediapipe==0.10.8`. That
     version was removed from PyPI; 0.10.21 is the newest release that still has
     `mp.solutions.hands`.
   - The smoke test then failed with `ModuleNotFoundError: No module named 'sklearn'`
     (`utils/pointconv_util.py` is imported by `model/baseline.py`); I added scikit-learn
     1.3.2.
   - The smoke test then passed: 25 outputs of shape (2, 6, 5120), finite loss.
4. **Memory and speed.** Batch 4 runs out of GPU memory. Batch 2 peaks at about 10 GB
   in a standalone test (13.4 GB in the real run) at about 1.1 s/step, or ~15.5 min per
   epoch with 837 steps. The paper's 30 epochs would take about 8 h, so I reduced the
   schedule to 15 epochs.
5. **MediaPipe cache.** The loader builds a new `Hands` object and runs it for every frame
   in every epoch. Since the detector is fresh each time, the result depends only on the
   image.
   - `docker/hand_cache.py` runs that exact call once per stored frame: 64,037 frames,
     with a hand found in 37,090.
   - `docker/cached_hands.py` replays the results inside the unchanged `train_DDP.py` and
     `test_DDP.py`, keyed by the SHA-1 of the pixels, and falls back to real MediaPipe on
     a miss.
6. **First training run OOM-killed.** The container (capped at 20 GB) was killed by
   SIGKILL at the start of epoch 2, with `OOMKilled=true`.
   - Cause: validation batches hold 4 full-length clips as float64 (up to 84 frames, about
     100 MB per clip). With 8 workers and prefetching, plus Inductor's compiler
     subprocesses, memory went over the cap.
   - Fix: 3 workers, `TORCHINDUCTOR_COMPILE_THREADS=1`, and a compact float32 hand cache.
   - A 2-epoch test on a small subset that included both validation videos peaked at
     7.1 GiB.
   - A test-path check (`test_DDP.py` plus the summary script on one video) passed.
7. **Full run.** Restarted from scratch rather than from the epoch-1 checkpoint, because
   the resume path in `train_DDP.py` restores only the weights, not the optimizer or
   scheduler state.
   - `torchrun --nproc_per_node 1 train_DDP.py`: 1674 training clips, 15 epochs,
     20:04–00:00 UTC (about 4 h of GPU time). Container memory stayed around 17 GiB of 20.
   - Training loss went 1667 → 1541. Validation loss went 144 → 157 (epoch 6) →
     126–129 (epochs 10–14) → 141 (epoch 15).
   - `test_DDP.py` ran the epoch-15 checkpoint on the seen and unseen v2 tests with the
     paper's post-processing.
   - `docker/summarize.py` repeats `eval.py`'s arithmetic: per-clip ten-stage means, then
     a mean per video, then a mean over videos; the overall is weighted 2 → 1. Applied to
     the paper's per-stage values, this weighting gives 15.27 and 17.61 for its 15.2 and
     17.6.

## Result

`docker/results/metrics.txt` (epoch 15, error in cm):

```
set                 videos clips  overall(w) mean  |    10%    20%    30%    40%    50%    60%    70%    80%    90%   100%
  seen_epoch_15/10_5            96    23.18  21.40 |  34.57  31.47  29.34  26.65  22.95  19.55  15.49  12.40  10.66  10.92
  seen_epoch_15/11_5           101    19.61  19.04 |  24.15  23.04  21.72  20.13  18.45  17.04  16.54  16.30  16.34  16.70
  seen_epoch_15/2_5            122    18.61  17.17 |  28.97  26.13  23.12  20.24  17.57  14.92  12.37  10.19   9.40   8.80
  seen_epoch_15/4_5            112    20.69  19.45 |  28.23  26.57  25.27  23.95  21.06  17.42  13.96  12.76  12.48  12.84
  seen_epoch_15/5_5            184    16.38  16.03 |  19.80  18.65  17.47  16.26  15.28  14.66  14.28  14.28  14.55  15.09
  seen_epoch_15/9_5            149    20.57  19.01 |  30.76  28.56  26.14  23.90  19.83  16.06  12.67  11.10  10.31  10.82
seen_epoch_15             6   764    19.84  18.69 |  27.75  25.74  23.84  21.86  19.19  16.61  14.22  12.84  12.29  12.53
  unseen_epoch_15/7_3             98    20.72  19.64 |  25.60  24.88  24.49  23.64  22.53  20.67  16.97  13.90  12.27  11.48
  unseen_epoch_15/7_4            106    22.13  21.03 |  27.12  26.50  25.79  25.19  24.37  21.79  18.08  14.86  13.41  13.19
  unseen_epoch_15/8_1            103    24.93  24.17 |  30.41  28.84  27.05  25.62  24.65  23.67  21.94  19.98  19.62  19.90
  unseen_epoch_15/8_2             91    19.63  18.98 |  24.70  23.13  21.47  20.12  18.98  17.81  16.73  15.75  15.52  15.58
unseen_epoch_15           4   398    21.85  20.96 |  26.96  25.84  24.70  23.64  22.63  20.99  18.43  16.12  15.21  15.04
```

| setting | Ovr. | 10% | 50% | 100% |
|---|---|---|---|---|
| paper T2 D2 seen (v1+v2 test, 30 ep, batch 32, 3 seeds) | 15.2 | 22.0 | 17.9 | 7.1 |
| this run, v2 seen (v2-only train, 15 ep, batch 2, 1 seed) | 19.84 | 27.75 | 19.19 | 12.53 |
| paper T2 D2 unseen | 17.6 | 22.7 | 19.7 | 11.0 |
| this run, v2 unseen | 21.85 | 26.96 | 22.63 | 15.04 |

The gaps are +4.6 cm on seen and +4.3 cm on unseen, and they are largest at the late
stages (+5.4 and +4.0 cm at 100 %). The likely causes, none of which could be isolated
within budget:
- **Training data:** the v1 training videos (bathroomCabinet, bathroomCounter, drawer,
  kitchenCounter, nightstand) are missing, so the training set is roughly half of the
  paper's.
- **Batch size:** 2 instead of 32. BatchNorm1d in every head sees 2 samples, and with
  Adam this is a much noisier optimisation.
- **Schedule:** 15 epochs instead of 30. Validation loss was still noisy (126 → 141
  between epochs 12 and 15).
- **Seeds:** one seed, where the paper averages three.
- **Test set:** the paper's D2 tests also contain v1 videos.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/ai4ce__EgoPAT3Dv2.git
cd ai4ce__EgoPAT3Dv2
docker build -t osrr/ai4ce__egopat3dv2:demo .
docker run --rm --gpus all osrr/ai4ce__egopat3dv2:demo            # smoke test, prints [demo] RESULT: PASS
# full pipeline (<data> = empty host folder, ~5 GB; ~36 GB transferred; ~4.5 h on a 16 GB laptop GPU)
docker run --rm -v <data>:/data osrr/ai4ce__egopat3dv2:demo python docker/fetch_v2_subset.py /data --workers 32
docker run --rm -v <data>:/data osrr/ai4ce__egopat3dv2:demo python docker/hand_cache.py /data --procs 14
docker run --rm --gpus all --shm-size=8g --memory=20g -e EPOCHS=15 -e BATCH=2 \
    -v <data>:/data osrr/ai4ce__egopat3dv2:demo bash docker/train_eval.sh /data
cat <data>/run/metrics.txt
```

On larger GPUs, use `BATCH=8` (the paper's per-GPU batch) and `EPOCHS=30`.

## Limitations / notes

- **Data:** only the v2 half of the benchmark is public with RGB. Experiment 1 (T1/D1,
  Table I) and the v1 parts of Experiment 2 cannot be reproduced.
- **No weights:** none are released. The comparison above comes from one retraining on
  a reduced schedule, not from the authors' model.
- **MediaPipe:** 0.10.21 instead of 0.10.8, so hand detections may differ slightly from
  the authors'. Results are replayed from a cache computed with the loader's exact call;
  this changes speed, not values.
- **Upstream quirks, kept as-is:**
  - The loader writes `lm.x` into both coordinates of each hand landmark
    (`handLM[idx, id*2+1] = lm.x`).
  - Images are fed unnormalised (0–255) to the ImageNet ConvNeXt.
  - `train()` accumulates `total_loss` as a tensor across all steps.
  - The camera intrinsics in the post-processing are hard-coded.
  - `eval.py`'s `--mode` flag is declared with `action='store_true'` and a string default.
- **Memory:** validation clips are padded to the longest clip and stored as float64,
  about 100 MB per clip. Use few loader workers on machines with less than ~32 GB of RAM.
- **CPU:** there is no CPU path; the loss helpers call `.cuda()`.
- **Training-set size:** 1674 training clips rather than the 1640 counted with the v1
  loader's `> 0.1` threshold. The v2 loader keeps clips whose last label coordinate is
  `> 0`.
