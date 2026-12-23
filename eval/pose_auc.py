"""
Relative-pose AUC, as in COLMAP's own benchmark (benchmark/reconstruction/evaluation/utils.py, version 4.2.1).
"""
from argparse import ArgumentParser
from itertools import permutations
from pathlib import Path

import numpy as np
import pycolmap

from ffglomap.data import eth3d, imc2021

THRESHOLDS = (1.0, 3.0, 5.0)  # degrees

POSITION_ACCURACY = {"eth3d": 0.001, "imc2021": 0.0}


def load_models(sparse_dir: Path) -> list[pycolmap.Reconstruction]:
    """
    All models of one run (sparse/0, sparse/1, ...). Empty if the run produced none.
    """
    return [pycolmap.Reconstruction(str(p.parent)) for p in sorted(Path(sparse_dir).glob("*/images.bin"))]


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """
    Angle between two vectors. The sign counts: opposite directions are 180 degrees apart.
    """
    a, b = a / max(1e-10, np.linalg.norm(a)), b / max(1e-10, np.linalg.norm(b))
    return np.rad2deg(np.arccos(np.clip(a @ b, -1, 1)))


def relative_pose_error(est: pycolmap.Rigid3d, gt: pycolmap.Rigid3d, position_accuracy: float) -> float:
    """
    The larger of the rotation error and the translation-direction error, in degrees.

    If the true cameras are closer than `position_accuracy`, the direction is meaningless and only rotation counts.
    """
    rotation = np.rad2deg((est.inverse() * gt).rotation.angle())
    if np.linalg.norm(gt.translation) < position_accuracy:
        return rotation
    return max(rotation, angle_deg(est.translation, gt.translation))


def pose_errors(gt: pycolmap.Reconstruction, models: list[pycolmap.Reconstruction],
                position_accuracy: float) -> np.ndarray:
    """
    Errors of all ordered pairs of ground-truth images. A pair that no model contains gets 180 degrees.

    If several models contain a pair, each adds one error, as in COLMAP.
    """
    gt_poses = {im.name: im.cam_from_world() for im in gt.images.values()}
    model_poses = [{im.name: im.cam_from_world() for im in m.images.values()} for m in models]
    unknown = {name for poses in model_poses for name in poses} - set(gt_poses)
    if unknown:  # COLMAP counts these as errors, but here it can only mean that the names do not match
        raise ValueError(f"images not in the ground truth: {sorted(unknown)[:3]}")

    errors = []
    for a, b in permutations(gt_poses, 2):
        b_from_a_gt = gt_poses[b] * gt_poses[a].inverse()
        found = [p[b] * p[a].inverse() for p in model_poses if a in p and b in p]
        errors += [relative_pose_error(est, b_from_a_gt, position_accuracy) for est in found] or [180.0]
    return np.array(errors)


def auc(errors: np.ndarray, thresholds=THRESHOLDS, min_error: float = 0.0) -> np.ndarray:
    """
    Area under the curve "share of pairs with error <= x", for x from 0 to each threshold, in percent.

    Errors up to `min_error` count as perfect. COLMAP passes the position accuracy here too, although one is in metres
    and the other in degrees. We keep that to get the same numbers.
    """
    if len(errors) == 0:
        raise ValueError("no errors to evaluate")
    x = np.sort(errors)
    y = np.arange(1, len(x) + 1) / len(x)
    if min_error > 0:
        k = np.searchsorted(x, min_error, side="right")
        x, y = np.r_[0, min_error, x[k:]], np.r_[k / len(y), k / len(y), y[k:]]
    else:
        x, y = np.r_[0, x], np.r_[0, y]

    result = []
    for t in thresholds:
        k = np.searchsorted(x, t, side="right")
        result.append(100 * np.trapezoid(np.r_[y[:k], y[k - 1]], np.r_[x[:k], t]) / t)
    return np.array(result)


def score(dataset: str, gt: pycolmap.Reconstruction, models: list[pycolmap.Reconstruction]) -> np.ndarray:
    """
    AUC@1/3/5 of one run on one scene or bag.
    """
    accuracy = POSITION_ACCURACY[dataset]
    return auc(pose_errors(gt, models, accuracy), min_error=accuracy)


if __name__ == "__main__":
    parser = ArgumentParser(description="Score one run.")
    parser.add_argument("--dataset", choices=POSITION_ACCURACY, required=True)
    parser.add_argument("--scene", required=True, help="e.g. courtyard or british_museum/25bag_003")
    parser.add_argument("--sparse", type=Path, required=True, help="folder with the models 0/, 1/, ...")
    args = parser.parse_args()
    if not args.sparse.is_dir():
        parser.error(f"no such folder: {args.sparse}")

    gt = eth3d.load_scene(args.scene) if args.dataset == "eth3d" else imc2021.load_bag(args.scene)
    for t, a in zip(THRESHOLDS, score(args.dataset, gt, load_models(args.sparse)), strict=True):
        print(f"AUC@{t:g}: {a:.2f}")
