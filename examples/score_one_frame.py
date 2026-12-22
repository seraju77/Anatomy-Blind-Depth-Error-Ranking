"""Score the depth error of one endoscopic frame with an (untrained or trained) cue head.

    python examples/score_one_frame.py path/to/frame.png [--weights heads.pt]

The depth model is Depth Anything V2 Small (Hugging Face), used frozen. Without ``--weights``
the head is randomly initialised, which is only useful to check shapes and timing. Trained
weights are produced by ``notebooks/1_development.ipynb`` (file ``frozen_heads.pt``).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anatomyblind import CUE_NAMES, LocalHead, ContextHead, local_cues, switch_off_constant_inputs  # noqa: E402

MEAN, STD, SIZE, RES = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), 364, 112


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--head", choices=["local", "context"], default="local")
    ap.add_argument("--weights", default=None, help="state dict of the chosen head (with mu/sd buffers)")
    ap.add_argument("--out", default="score.npy")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    from transformers import AutoModelForDepthEstimation
    model = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").eval().to(dev)
    for p in model.parameters():
        p.requires_grad_(False)

    img = torch.from_numpy(np.asarray(Image.open(a.image).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR))).float() / 255
    img = img.permute(2, 0, 1)[None].to(dev)
    with torch.no_grad():
        x = (img - torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)) / torch.tensor(STD, device=dev).view(1, 3, 1, 1)
        d = model(pixel_values=x).predicted_depth                                 # one depth pass
        d = F.interpolate(d[:, None], (SIZE, SIZE), mode="bilinear", align_corners=False)[:, 0]
        c = local_cues(img, d)                                                    # 1 x 12 x 364 x 364
        c = F.interpolate(c, (RES, RES), mode="bilinear", align_corners=False)    # 1 x 12 x 112 x 112

    head = (LocalHead(12, "rf5") if a.head == "local" else ContextHead(12)).to(dev).eval()
    if a.weights:
        head.load_state_dict(torch.load(a.weights, map_location=dev))
        off = switch_off_constant_inputs(head)
        print("inputs switched off:", [CUE_NAMES[i] for i in off])
    with torch.no_grad():
        o = head(c)[0].cpu().numpy()                                              # higher = larger expected error
    np.save(a.out, o)
    print(f"saved {a.out}: score map {o.shape}, ranks the depth error within the frame")


if __name__ == "__main__":
    main()
