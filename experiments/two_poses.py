"""
How often is the depth-aware pose (D) of a pair better than the classical one (C), and what could a perfect choice gain?

    python -m experiments.two_poses units=mini

Scores the poses of scripts/poses.py against ground truth. A perfect choice between two noisy estimates always gains
something, so "C or C2" is the control: C2 is C with another random seed. Only a gain beyond it can come from depth.
Errors of every pair go to <work>/experiments/two_poses.csv.
"""

from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import pycolmap
from omegaconf import DictConfig

from eval.pose_auc import auc, relative_pose_error
from ffglomap.data import DATASETS, Dataset

POSES = ("D", "C", "C2", "F")
CHOICES = {
    "always D": ("D",),
    "always C": ("C",),
    "always F": ("F",),
    "perfect, D or C": ("D", "C"),
    "perfect, C or C2": ("C", "C2"),
}


def add_errors(table: pd.DataFrame, gt: pycolmap.Reconstruction, position_accuracy: float) -> pd.DataFrame:
    """
    The pairs of `table` whose images are both in `gt`, with the error of each pose for (a, b) and for (b, a). They
    differ, because the direction is seen from another camera.
    """
    truth = {im.name: im.cam_from_world() for im in gt.images.values()}
    table = table[table.a.isin(truth) & table.b.isin(truth)].copy()
    true = [truth[b] * truth[a].inverse() for a, b in zip(table.a, table.b, strict=True)]
    for k in POSES:
        rotations = table[[f"{k}_q{c}" for c in "xyzw"]].to_numpy()
        translations = table[[f"{k}_t{c}" for c in "xyz"]].to_numpy()
        errors = np.full((len(table), 2), np.nan)  # NaN where there is no pose
        for i in np.flatnonzero(table[f"{k}_inliers"].notna()):
            pose = pycolmap.Rigid3d(pycolmap.Rotation3d(rotations[i]), translations[i])
            errors[i, 0] = relative_pose_error(pose, true[i], position_accuracy)
            errors[i, 1] = relative_pose_error(pose.inverse(), true[i].inverse(), position_accuracy)
        table[[f"{k}_err_ab", f"{k}_err_ba"]] = errors
    return table


def is_scored(table: pd.DataFrame, min_inliers: int, min_inlier_ratio: float) -> pd.Series:
    """
    D and C both exist, and at least one of them passes COLMAP's check.
    """
    passes = {
        k: (table[f"{k}_inliers"] >= min_inliers)
        & (table[f"{k}_inliers"] >= min_inlier_ratio * table.matches)
        for k in ("D", "C")
    }
    return table.D_inliers.notna() & table.C_inliers.notna() & (passes["D"] | passes["C"])


def summarise(pairs: pd.DataFrame) -> dict:
    """
    AUC@3 over all ordered pairs, for each way of choosing one pose per pair.
    """
    mean = {k: pairs[[f"{k}_err_ab", f"{k}_err_ba"]].mean(axis=1) for k in POSES}
    result = {"scored pairs": len(pairs), "D better, %": 100 * (mean["D"] < mean["C"]).mean()}
    for name, options in CHOICES.items():
        errors = np.stack([pairs[[f"{k}_err_ab", f"{k}_err_ba"]].to_numpy() for k in options])
        best = np.argmin([mean[k] for k in options], axis=0)
        result[name] = auc(errors[best, np.arange(len(pairs))].ravel())[1]
    return result


def score_unit(cfg: DictConfig, data: Dataset, unit: str) -> pd.DataFrame:
    table = pd.read_csv(Path(cfg.poses) / data.name / f"{unit.split('/')[0]}.csv")
    table = add_errors(table, data.load_data(unit), data.position_accuracy)
    table["scored"] = is_scored(table, cfg.min_inliers, cfg.min_inlier_ratio)
    table.insert(0, "dataset", data.name)
    table.insert(1, "unit", unit)
    return table


@hydra.main(version_base="1.3", config_path="../conf", config_name="two_poses")
def main(cfg: DictConfig) -> None:
    tables = []
    for name, dataset in DATASETS.items():
        data = dataset(cfg.machine.datasets)
        for unit in cfg.units[name] or [u for scene in data.scenes() for u in data.units(scene)]:
            tables.append(score_unit(cfg, data, unit))
    pairs = pd.concat(tables, ignore_index=True)
    Path(cfg.output).parent.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(cfg.output, index=False)

    scored = pairs[pairs.scored].groupby(["dataset", "unit"])
    per_unit = pd.DataFrame({key: summarise(group) for key, group in scored}).T
    per_unit.index.names = ["dataset", "unit"]
    if len(per_unit) <= 20:
        print(per_unit.round(1).to_string(), "\n")
    print("Mean AUC@3 of pairs. Every scene or bag counts equally.")
    print(per_unit.groupby("dataset").mean().round(1).T.to_string())


if __name__ == "__main__":
    main()
