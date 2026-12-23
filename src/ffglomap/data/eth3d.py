"""
ETH3D high-res multi-view, undistorted DSLR images. Depth and poses are metric (metres).
"""

from functools import cache
from pathlib import Path

import numpy as np
import pycolmap

from ffglomap.data.split import check_allowed
from ffglomap.paths import datasets_root


def _root(scene: str, allow_test: bool) -> Path:
    check_allowed("eth3d", scene, allow_test)
    return datasets_root() / "eth3d" / "scenes" / scene


def image_dir(scene: str, allow_test: bool = False) -> Path:
    """
    Folder that the image names in the reconstruction are relative to.
    """
    return _root(scene, allow_test) / "images"


def load_scene(scene: str, allow_test: bool = False) -> pycolmap.Reconstruction:
    """
    Ground truth of a scene, exactly as ETH3D ships it.
    """
    return pycolmap.Reconstruction(str(_root(scene, allow_test) / "dslr_calibration_undistorted"))


@cache
def _original_cameras(root: Path) -> dict[str, pycolmap.Camera]:
    rec = pycolmap.Reconstruction(str(root / "dslr_calibration_jpg"))
    return {Path(im.name).name: rec.cameras[im.camera_id] for im in rec.images.values()}


def load_depth(scene: str, name: str, camera: pycolmap.Camera, long_side: int = 1600,
               allow_test: bool = False) -> np.ndarray:
    """
    Laser z-depth of an undistorted image, (H, W) float32, NaN where unknown. Read it with `depth_at`.

    The files hold scattered laser points (about 1 pixel in 10) in the original, distorted image. They are projected
    into the undistorted image on a coarser grid, `long_side` pixels wide, so that most pixels get a value.
    A pixel hit by several points keeps the nearest one, or becomes NaN if they differ by more than 5 %
    (a depth edge, where the true value is ambiguous).
    """
    root, name = _root(scene, allow_test), Path(name).name
    path = root / "ground_truth_depth" / "dslr_images" / name
    if not path.exists():
        raise FileNotFoundError(f"no ground-truth depth for {scene}/{name}")
    original = _original_cameras(root)[name]
    D = np.fromfile(path, "<f4").reshape(original.height, original.width)
    v, u = np.nonzero(np.isfinite(D) & (D > 0))
    z = D[v, u]
    rays = np.asarray(original.cam_from_img(np.stack([u, v], 1) + 0.5), float)[:, :2]
    xy = camera.img_from_cam(np.c_[rays, np.ones(len(rays))])

    s = long_side / max(camera.width, camera.height)
    W, H = round(camera.width * s), round(camera.height * s)
    x, y = np.floor(xy * [W / camera.width, H / camera.height]).T
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)  # also drops NaN
    idx, z = (y[ok] * W + x[ok]).astype(int), z[ok]
    near = np.full(W * H, np.inf, np.float32)
    far = np.zeros(W * H, np.float32)
    np.minimum.at(near, idx, z)
    np.maximum.at(far, idx, z)
    near[(far == 0) | (far > 1.05 * near)] = np.nan
    return near.reshape(H, W)
