"""
ETH3D high-res multi-view, undistorted DSLR images. Depth and poses are metric (metres).
"""

from functools import cache
from pathlib import Path

import numpy as np
import pycolmap

from ffglomap.data.dataset import Dataset


class ETH3D(Dataset):
    name = "eth3d"
    position_accuracy = 0.001
    shared_focal = True

    def image_names(self, scene: str) -> list[str]:
        return sorted(img.name for img in self.load_data(scene).images.values())

    def units(self, scene: str) -> list[str]:
        return [scene]

    def load_data(self, unit: str) -> pycolmap.Reconstruction:
        return pycolmap.Reconstruction(str(self._root(unit) / "dslr_calibration_undistorted"))

    def load_depth(
        self,
        scene: str,
        name: str,
        long_side: int = 1600,
    ) -> np.ndarray:
        """
        Laser z-depth of an undistorted image, (H, W) float32, NaN where unknown. Read it with `depth_at`.

        The files hold scattered laser points (about 1 pixel in 10) in the original, distorted image. They are projected
        into the undistorted image on a coarser grid, `long_side` pixels wide, so that most pixels get a value.
        A pixel hit by several points keeps the nearest one, or becomes NaN if they differ by more than 5 %
        (a depth edge, where the true value is ambiguous).
        """
        root, name = self._root(scene), Path(name).name
        path = root / "ground_truth_depth" / "dslr_images" / name
        if not path.exists():
            raise FileNotFoundError(f"no ground-truth depth for {scene}/{name}")
        original = self._cameras(root / "dslr_calibration_jpg")[name]
        camera = self._cameras(root / "dslr_calibration_undistorted")[name]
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

    @staticmethod
    @cache
    def _cameras(model: Path) -> dict[str, pycolmap.Camera]:
        """
        Camera of each image in a COLMAP model, by file name without folders.
        """
        rec = pycolmap.Reconstruction(str(model))
        return {Path(im.name).name: rec.cameras[im.camera_id] for im in rec.images.values()}
