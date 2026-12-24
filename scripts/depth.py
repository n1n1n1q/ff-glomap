"""
MoGe-2 depth for all images of a scene, one file per image.

    python scripts/depth.py dataset=eth3d 'scenes=[courtyard]'

Each file holds `depth` (z-depth, NaN where MoGe-2 gives none) and `focal` (MoGe-2's own estimate, in original pixels).
The depth map covers the whole image but may be smaller, so read it with `ffglomap.data.depth_at`.
"""

import hashlib
from pathlib import Path

import hydra
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from moge.model.v2 import MoGeModel
from omegaconf import DictConfig
from PIL import Image

from ffglomap.data import DATASETS

REPO, REVISION = "microsoft/moge-2-vitl-normal", "645fabb53d03bef4aba84af20855c47b5dc0fe50"
SHA256 = "280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01"


def load_model() -> MoGeModel:
    path = Path(hf_hub_download(REPO, "model.pt", revision=REVISION))
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise RuntimeError(f"unexpected weights in {path}")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return MoGeModel.from_pretrained(path).to(device).eval()


@torch.inference_mode()
def predict(model: MoGeModel, image: Image.Image, long_side: int) -> tuple[np.ndarray, float]:
    """
    Depth map, and focal length in pixels of the image passed in.
    """
    width = image.width
    if max(image.size) > long_side:
        s = long_side / max(image.size)
        image = image.resize((round(image.width * s), round(image.height * s)), Image.Resampling.LANCZOS)
    device = next(model.parameters()).device
    x = torch.from_numpy(np.array(image, np.float32) / 255).permute(2, 0, 1).to(device)
    out = model.infer(x, use_fp16=device.type == "cuda")  # half precision crashes on the Mac
    depth = out["depth"].cpu().numpy()
    focal = float(out["intrinsics"][0, 0]) * width  # MoGe-2 gives it relative to the width
    return np.where(np.isfinite(depth), depth, np.nan).astype(np.float32), focal


@hydra.main(version_base="1.3", config_path="../conf", config_name="depth")
def main(cfg: DictConfig) -> None:
    data = DATASETS[cfg.dataset](cfg.machine.datasets, cfg.allow_test)
    model = None
    for scene in cfg.scenes or data.scenes():
        output = Path(cfg.output) / scene
        output.mkdir(parents=True, exist_ok=True)
        names = data.image_names(scene)
        files = {name: output / f"{Path(name).stem}.npz" for name in names}
        todo = [name for name in names if not files[name].exists()]
        for name in todo:
            model = model or load_model()
            image = Image.open(data.image_dir(scene) / name).convert("RGB")
            depth, focal = predict(model, image, cfg.long_side)
            part = files[name].with_suffix(".part")
            with part.open("wb") as f:
                np.savez(f, depth=depth, focal=focal)
            part.rename(files[name])  # an interrupted run never leaves half a file
        print(f"{scene}: {len(todo)} of {len(names)} images were new", flush=True)


if __name__ == "__main__":
    main()
