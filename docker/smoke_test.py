"""Dataset-free check of the EgoPAT3Dv2 stack: builds the paper's model
(ConvNeXt-Tiny + hand MLP + LSTM, RGB_Ori loss) from the released config, runs
one forward/backward pass on a random 2-clip batch and one MediaPipe call.
Prints ``[demo] RESULT: PASS`` on success."""
import os
import sys

import mediapipe as mp
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from configs.cfg_utils import load_cfg  # noqa: E402
from loss import rgbloss  # noqa: E402
from model.baseline import Baseline_RGB  # noqa: E402


def main():
    cfg = load_cfg(os.path.join(REPO, "configs", "cn_t_post_hand_newloss_1_d1_seen.yaml"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[demo] device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'})")
    if device != "cuda":
        print("[demo] the loss helpers call .cuda(): a GPU is required")
        print("[demo] RESULT: FAIL")
        return 1
    torch.manual_seed(0)
    model = Baseline_RGB(cfg=cfg).to(device).train()
    n_params = sum(p.numel() for p in model.rgb_backbone.parameters())
    print(f"[demo] ConvNeXt-Tiny backbone params: {n_params}")

    batch, length = 2, 25
    rgb = torch.rand(batch, length, 3, 224, 224, device=device) * 255
    hand_lm = torch.rand(batch, length, 42, device=device)
    hand = torch.rand(batch, length, 2)
    gt = torch.rand(batch, length, 3, device=device) - 0.5
    pred = model(img=rgb, hand=hand_lm, LEGHTN=[length], cfg=cfg)
    loss = rgbloss(pred=pred, gt=gt, hand=hand, length=torch.tensor([length, length - 5]), train=True)
    loss.backward()
    print(f"[demo] {len(pred)} per-frame outputs of shape {tuple(pred[0].shape)}; loss {float(loss):.4f}")

    with mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1,
                                  min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands:
        res = hands.process(np.zeros((224, 224, 3), dtype=np.uint8))
    print(f"[demo] MediaPipe on a blank frame: hands={res.multi_hand_landmarks}")

    ok = len(pred) == length and tuple(pred[0].shape) == (batch, 6, 5120) and np.isfinite(float(loss))
    print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
