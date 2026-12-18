#!/usr/bin/env bash
# Train EgoPAT3Dv2 (ConvNeXt-Tiny + hand features + L_Hand + L_Time, the
# configs/cn_t_post_hand_newloss_1_d1_seen.yaml model) on the public v2 scenes,
# then run test_DDP.py on the seen and unseen v2 test videos and summarise the
# 10-stage errors with docker/summarize.py.
#
# Usage: bash docker/train_eval.sh <data_dir>
#   <data_dir> holds RGB_v2.hdf5, annotation_v2.hdf5 and hands_v2.npz
#   (docker/fetch_v2_subset.py, docker/hand_cache.py).  Outputs go to
#   <data_dir>/run (experiment/ folder, logs, metrics).
# Env: EPOCHS (30), BATCH (8 = paper's per-GPU batch), WORKERS (3),
#      SEED (1), TEST_EPOCHS ("$EPOCHS", space-separated list).
set -euo pipefail
DATA=$(realpath "$1")
REPO=$(dirname "$(dirname "$(realpath "$0")")")
EPOCHS=${EPOCHS:-30}
BATCH=${BATCH:-8}
WORKERS=${WORKERS:-3}
# Each validation batch holds full-length clips as float64 (~100 MB per clip),
# so few loader workers keep host RAM bounded; one Inductor compile thread
# avoids a pool of compiler subprocesses.
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-1}
SEED=${SEED:-1}
TEST_EPOCHS=${TEST_EPOCHS:-$EPOCHS}
NAME=egopat3dv2_v2only
RUN="$DATA/run"
mkdir -p "$RUN/configs"
cd "$RUN"

write_cfg() {  # $1 = file, $2 = SEEN (True/False)
    cat > "$1" <<EOF
SEED: $SEED
DATA:
  DATA_ROOT: '$DATA/RGB_v2.hdf5'
  ENHANCED: True
  ENHANCED_ANNO: '$DATA/annotation_v2.hdf5'
  DATA_LOADER:
    BATCH_SIZE: $BATCH
    NUM_WORKERS: $WORKERS
MODEL:
  MODEL_NAME: '$NAME'
  ARCH:
    POINTCLOUD: False
    RGB: True
    RGB_BACKBONE: 'ConvNext_Tiny'
    POS_ENCODING: None
TRAINING:
  NUM_EPOCHS: $EPOCHS
  OPTIMIZER: 'Adam'
  LEARNING_RATE: 0.0001
  DECAY_RATE: 1e-05
  LOSS: 'RGB_Ori'
TESTING:
  SEEN: $2
  DATASET: '$DATA/RGB_v2.hdf5'
  ENHANCED: True
EOF
}
write_cfg configs/seen.yaml True
write_cfg configs/unseen.yaml False

CKPT_DIR="$RUN/experiment/$NAME/checkpoints"
if [ ! -f "$CKPT_DIR/$NAME-0.000000-$(printf %04d "$EPOCHS").pth" ]; then
    echo "[train] $EPOCHS epochs, batch $BATCH, seed $SEED"
    torchrun --standalone --nnodes 1 --nproc_per_node 1 \
        "$REPO/docker/cached_hands.py" "$DATA/hands_v2.npz" train_DDP.py \
        --config_file configs/seen.yaml
fi

for ep in $TEST_EPOCHS; do
    ckpt="$CKPT_DIR/$NAME-0.000000-$(printf %04d "$ep").pth"
    for split in seen unseen; do
        echo "[test] epoch $ep, $split"
        mkdir -p "experiment/$NAME/eval"
        python "$REPO/docker/cached_hands.py" "$DATA/hands_v2.npz" test_DDP.py \
            --model_epoch "$NAME/${split}_epoch_$ep" --checkpoint "$ckpt" \
            --config_file "configs/$split.yaml" > "experiment/$NAME/eval/test_${split}_$ep.log" 2>&1
    done
done
python "$REPO/docker/summarize.py" "experiment/$NAME/result" | tee "$RUN/metrics.txt"
