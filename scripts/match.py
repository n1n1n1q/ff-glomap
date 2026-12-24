"""
LoMa-B matches between all images of a scene, as one COLMAP database per ETH3D scene or IMC2021 landmark.

    python scripts/match.py dataset=eth3d 'scenes=[courtyard]'

The images are read at their original size. LoMa shrinks them itself (to 1024 pixels to find keypoints), and returns
positions relative to the image size, so keypoints are stored in original pixels, with COLMAP's convention that the
centre of the first pixel is (0.5, 0.5). The database has raw matches only, nothing is verified. Its focal lengths are
COLMAP's default guess, because the true ones must stay unknown.
"""

from itertools import combinations
from pathlib import Path
from time import time

import hydra
import numpy as np
import pycolmap
import torch
from loma import LoMa, LoMaB
from loma.loma import filter_matches, to_pixel_coords
from omegaconf import DictConfig
from PIL import Image

from ffglomap.data import DATASETS


@torch.inference_mode()
def match(model: LoMa, a: tuple, b: tuple, threshold: float) -> np.ndarray:
    """
    Pairs of keypoint indices, (N, 2). `a` and `b` are the keypoints and descriptors of two images.
    """
    scores = model(a[0], b[0], a[1], b[1])["scores"]
    partner = filter_matches(scores, threshold)[0][0].cpu().numpy()  # -1: no match
    first = np.flatnonzero(partner >= 0)
    return np.stack([first, partner[first]], axis=1).astype(np.uint32)


def match_scene(model: LoMa, folder: Path, names: list[str], path: Path, cfg: DictConfig) -> int:
    """
    Writes the database and returns the number of matches.
    """
    features, total = [], 0
    with pycolmap.Database.open(path) as db:
        for i, name in enumerate(names, start=1):
            with Image.open(folder / name) as image:
                w, h = image.size
            keypoints, descriptors, _, _ = model.detect_and_describe(str(folder / name), cfg.keypoints)
            features.append((keypoints, descriptors))
            camera = pycolmap.Camera.create_from_model_name(i, "SIMPLE_RADIAL", 1.2 * max(w, h), w, h)
            db.write_camera(camera, use_camera_id=True)
            db.write_image(pycolmap.Image(name=name, camera_id=i, image_id=i), use_image_id=True)
            db.write_keypoints(i, to_pixel_coords(keypoints[0], h, w).cpu().numpy().astype(np.float32))
        for i, j in combinations(range(len(names)), 2):
            matches = match(model, features[i], features[j], cfg.threshold)
            db.write_matches(i + 1, j + 1, matches)
            total += len(matches)
    return total


@hydra.main(version_base="1.3", config_path="../conf", config_name="match")
def main(cfg: DictConfig) -> None:
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    data = DATASETS[cfg.dataset](cfg.machine.datasets, cfg.allow_test)
    model = None
    for scene in cfg.scenes or data.scenes():
        path = output / f"{scene}.db"
        if path.exists():
            print(f"{scene}: already done, delete {path} to match it again")
            continue
        folder, names = data.image_dir(scene), data.image_names(scene)
        if not names:
            raise FileNotFoundError(f"no images in {folder}")
        model = model or LoMa(LoMaB(num_keypoints=cfg.keypoints))
        part, start = path.with_suffix(".part"), time()
        part.unlink(missing_ok=True)  # left over from an interrupted run
        total = match_scene(model, folder, names, part, cfg)
        part.rename(path)
        pairs = len(names) * (len(names) - 1) // 2
        print(
            f"{scene}: {len(names)} images, {total / pairs:.0f} matches per pair, {time() - start:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
