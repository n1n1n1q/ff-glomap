"""
Relative poses of all image pairs of a scene, from the matches of match.py and the depth of depth.py.

    python scripts/poses.py dataset=eth3d 'scenes=[courtyard]'

Every pair gets up to four poses:

- D, depth-aware: RePoseD with MoGe-2 depth.
- C, classical: the same RANSAC without depth.
- C2: C with another random seed. A control: a perfect choice between C and C2 gains by luck alone.
- F: C with MoGe-2's focal lengths. Shows whether D gains from the depth or only from a better focal length.
"""

# from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from itertools import combinations
from pathlib import Path

import h5py
import hydra
import numpy as np
import pandas as pd
import pycolmap
from omegaconf import DictConfig

from ffglomap.data import DATASETS, depth_at
from ffglomap.poses import Estimate, Ransac, centred, solve_classical, solve_depth, solve_known_focal


def load_pairs(database: Path, depth_dir: Path) -> list[dict]:
    """
    Everything `solve_pair` needs. Image sizes instead of cameras, because pycolmap cameras arrive empty in a worker.
    """
    images = []
    with pycolmap.Database.open(database) as db:
        for im in sorted(db.read_all_images(), key=lambda im: im.image_id):
            camera = db.read_camera(im.camera_id)
            xy = np.asarray(db.read_keypoints(im.image_id))[:, :2].astype(float)
            prior = np.load(depth_dir / f"{Path(im.name).stem}.npz")
            images.append(
                {
                    "id": im.image_id,
                    "name": im.name,
                    "size": (camera.width, camera.height),
                    "xy": xy,
                    "depth": depth_at(prior["depth"], xy, camera),
                    "focal": float(prior["focal"]),
                }
            )
        pairs = []
        for a, b in combinations(images, 2):
            matches = np.asarray(db.read_matches(a["id"], b["id"])).astype(int).reshape(-1, 2)
            sides = [
                {**im, "xy": im["xy"][m], "depth": im["depth"][m]}
                for im, m in zip((a, b), matches.T, strict=True)
            ]
            pairs.append(sides)
    return pairs


def solve_pair(pair: list[dict], shared_focal: bool, min_matches: int, ransac: Ransac) -> tuple[dict, dict]:
    """
    A row for the table, and the inliers of each pose. Poses with fewer than `min_matches` to start from are left out.
    """
    a, b = pair
    (x1, s1), (x2, s2) = (centred(im["xy"], im["size"]) for im in pair)
    d1, d2 = a["depth"], b["depth"]
    known = np.isfinite(d1) & np.isfinite(d2)
    focals, widths = (a["focal"] * s1, b["focal"] * s2), (a["size"][0] * s1, b["size"][0] * s2)

    poses: dict[str, Estimate] = {}
    if len(x1) >= min_matches:
        poses["C"] = solve_classical(x1, x2, shared_focal, ransac)
        poses["C2"] = solve_classical(x1, x2, shared_focal, replace(ransac, seed=ransac.seed + 1))
        poses["F"] = solve_known_focal(x1, x2, focals, ransac)
    if known.sum() >= min_matches:
        e = solve_depth(x1[known], x2[known], d1[known], d2[known], focals, widths, shared_focal, ransac)
        poses["D"] = replace(e, inliers=np.flatnonzero(known)[e.inliers])

    row = {"a": a["name"], "b": b["name"], "matches": len(x1), "matches_with_depth": int(known.sum())}
    for k, e in poses.items():
        row |= {f"{k}_inliers": len(e.inliers), f"{k}_f1": e.focals[0] / s1, f"{k}_f2": e.focals[1] / s2}
        row |= {f"{k}_q{c}": v for c, v in zip("xyzw", e.pose.rotation.quat, strict=True)}
        row |= {f"{k}_t{c}": v for c, v in zip("xyz", e.pose.translation, strict=True)}
    if "D" in poses:
        row |= {"D_scale": poses["D"].scale, "D_fallback": poses["D"].fallback}
    return row, {f"{a['id']}/{b['id']}/{k}": e.inliers for k, e in poses.items()}


@hydra.main(version_base="1.3", config_path="../conf", config_name="poses")
def main(cfg: DictConfig) -> None:
    data = DATASETS[cfg.dataset](cfg.machine.datasets, cfg.allow_test)
    output = Path(cfg.output)
    output.mkdir(parents=True, exist_ok=True)
    solve = partial(
        solve_pair,
        shared_focal=data.shared_focal,
        min_matches=cfg.min_matches,
        ransac=Ransac(**cfg.ransac),
    )
    # with ProcessPoolExecutor(cfg.machine.workers) as pool:
    for scene in cfg.scenes or data.scenes():
        data.check_allowed(scene)
        pairs = load_pairs(Path(cfg.matches) / f"{scene}.db", Path(cfg.depth) / scene)
        rows = []
        part = output / f"{scene}.part"
        with h5py.File(part, "w") as f:
            for row, inliers in map(solve, pairs, chunksize=8):
                rows.append(row)
                for key, indices in inliers.items():
                    f[key] = indices
        part.rename(output / f"{scene}.h5")
        pd.DataFrame(rows).to_csv(output / f"{scene}.csv", index=False)
        print(f"{scene}: {len(rows)} pairs", flush=True)


if __name__ == "__main__":
    main()
