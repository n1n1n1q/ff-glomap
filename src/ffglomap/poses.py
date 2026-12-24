"""
Relative pose of an image pair from its matches, with and without depth.

All solvers run the same RANSAC of the same library (PoseLib, RePoseD's fork). Points are given relative to the image
centre, in units where the long side of an image is 1600 pixels: see `centred`. The thresholds are in these units.
"""

from dataclasses import dataclass, field

import numpy as np
import poselib
import pycolmap

UNIT = 1600


@dataclass(frozen=True)
class Ransac:
    """
    The defaults are DGSfM's. Inliers are always counted by epipolar error alone, also in the depth-aware solver, so
    counts are comparable, but they can't show that the depth is wrong.
    """

    epipolar_error: float = 1.0
    reprojection_error: float = 12.0  # of points lifted with their depth; only the depth-aware solver uses it
    min_iterations: int = 1000
    max_iterations: int = 10000
    seed: int = 0

    def options(self) -> dict:
        # PoseLib silently ignores an option with a wrong name or in the wrong place
        return {
            "min_iterations": self.min_iterations,
            "max_iterations": self.max_iterations,
            "progressive_sampling": False,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class Estimate:
    """
    `pose` maps camera 1 to camera 2. Without depth, the length of its translation means nothing.
    """

    pose: pycolmap.Rigid3d
    focals: tuple[float, float]
    inliers: np.ndarray = field(repr=False)  # indices into the matches
    scale: float = np.nan  # factor for the depth of image 2 that makes it agree with image 1
    fallback: bool = False  # the estimated focal lengths were implausible, so the given ones were used


def centred(xy: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float]:
    """
    Points as the solvers want them, and the scale that was applied: focal lengths come back scaled by it too.
    """
    s = UNIT / max(size)
    return (xy - np.array(size) / 2) * s, s


def solve_classical(x1: np.ndarray, x2: np.ndarray, shared_focal: bool, ransac: Ransac) -> Estimate:
    """
    No depth, unknown focal lengths.
    """
    options = {"max_error": ransac.epipolar_error, "ransac": ransac.options()}
    if shared_focal:
        pair, info = poselib.estimate_shared_focal_relative_pose(x1, x2, np.zeros(2), options)
    else:
        pair, info = poselib.estimate_varying_focal_relative_pose(x1, x2, np.zeros(2), np.zeros(2), options)
    return Estimate(_rigid(pair.pose), _focals(pair), np.flatnonzero(info["inliers"]))


def solve_known_focal(
    x1: np.ndarray, x2: np.ndarray, focals: tuple[float, float], ransac: Ransac
) -> Estimate:
    """
    No depth, given focal lengths.
    """
    options = {"max_error": ransac.epipolar_error, "ransac": ransac.options()}
    pose, info = poselib.estimate_relative_pose(x1, x2, *map(_camera, focals), options)
    return Estimate(_rigid(pose), focals, np.flatnonzero(info["inliers"]))


def solve_depth(
    x1: np.ndarray,
    x2: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    given_focals: tuple[float, float],
    widths: tuple[float, float],
    shared_focal: bool,
    ransac: Ransac,
) -> Estimate:
    """
    RePoseD with the depth of every match, unknown focal lengths and an unknown scale between the two depth maps.

    DGSfM's rule: if a focal length is outside 0.4 to 4 image widths, solve again with the given ones.
    """
    options = {
        "max_errors": [ransac.reprojection_error, ransac.epipolar_error],
        "estimate_shift": False,
        "ransac": ransac.options(),
        "bundle": {"max_iterations": 100, "loss_type": "TRUNCATED_CAUCHY"},
    }
    if shared_focal:
        pair, info = poselib.estimate_monodepth_shared_focal_relative_pose(x1, x2, d1, d2, options)
    else:
        pair, info = poselib.estimate_monodepth_varying_focal_relative_pose(x1, x2, d1, d2, options)
    geometry, focals = pair.geometry, _focals(pair)
    fallback = not all(0.4 < f / w < 4 for f, w in zip(focals, widths, strict=True))
    if fallback:
        focals = given_focals
        cameras = map(_camera, focals)
        geometry, info = poselib.estimate_monodepth_relative_pose(x1, x2, d1, d2, *cameras, options)
    inliers = np.flatnonzero(info["inliers"])
    return Estimate(_rigid(geometry.pose), focals, inliers, geometry.scale, fallback)


def _camera(focal: float) -> dict:
    return {"model": "SIMPLE_PINHOLE", "width": -1, "height": -1, "params": [focal, 0, 0]}


def _focals(pair) -> tuple[float, float]:
    return pair.camera1.focal(), pair.camera2.focal()


def _rigid(pose) -> pycolmap.Rigid3d:
    return pycolmap.Rigid3d(pycolmap.Rotation3d(np.asarray(pose.R)), np.asarray(pose.t).ravel())
