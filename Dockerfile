# EgoPAT3Dv2 (ICRA 2024): 3D action-target prediction from egocentric RGB.
# Environment matching the README (Python 3.11, PyTorch 2.1.1 + CUDA 11.8 wheels,
# MediaPipe 0.10.21) plus the OSRR replication helpers in docker/.
#
# Build:
#   docker build -t osrr/ai4ce__egopat3dv2:demo .
#
# Quick check (no dataset needed; builds the model, runs one forward/backward
# pass with the paper's loss on random clips, and MediaPipe on one image):
#   docker run --rm --gpus all osrr/ai4ce__egopat3dv2:demo
#
# Full pipeline on the public v2 part of the dataset (see CLAUDE.md):
#   DATA=<data>   # host folder, ~4 GB after fetching (~40 GB transferred)
#   docker run --rm --gpus all -v $DATA:/data osrr/ai4ce__egopat3dv2:demo \
#       python docker/fetch_v2_subset.py /data             # frames -> /data/RGB_v2.hdf5
#   docker run --rm --gpus all -v $DATA:/data osrr/ai4ce__egopat3dv2:demo \
#       python docker/hand_cache.py /data                  # MediaPipe results cache
#   docker run --rm --gpus all --shm-size=8g -v $DATA:/data osrr/ai4ce__egopat3dv2:demo \
#       bash docker/train_eval.sh /data                    # train + test + metrics
FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

# gcc is needed by torch.compile (Triton builds small C helpers at runtime);
# libgl/libglib are runtime deps of OpenCV / MediaPipe.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential libgl1 libglib2.0-0 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --index-url https://download.pytorch.org/whl/cu118 \
        torch==2.1.1 torchvision==0.16.1
# mediapipe 0.10.8 (requirements.txt) is no longer on PyPI; 0.10.21 is the
# newest release that still ships the legacy mp.solutions.hands API.
RUN pip install numpy==1.26.0 h5py==3.10.0 Pillow==10.0.1 yacs==0.1.8 \
        mediapipe==0.10.21 opencv-python==4.8.1.78 opencv-contrib-python==4.8.1.78 \
        matplotlib==3.8.2 tqdm==4.65.0 pandas==2.1.3 \
        remotezip==0.12.6 requests==2.31.0 scikit-learn==1.3.2

RUN useradd -m -u 1000 egopat
WORKDIR /workspace/EgoPAT3Dv2
COPY --chown=egopat:egopat . .

# Cache the ImageNet ConvNeXt-Tiny weights used by model/baseline.py.
USER egopat
RUN python -c "import torchvision; torchvision.models.convnext_tiny(weights='IMAGENET1K_V1')"

CMD ["python", "docker/smoke_test.py"]
