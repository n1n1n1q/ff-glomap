"""
IMC2021 Phototourism test set. Poses are pseudo ground truth; each landmark has its own arbitrary scale.
"""

from pathlib import Path

import h5py
import numpy as np
import pycolmap
from PIL import Image

from ffglomap.data.dataset import Dataset


class IMC2021(Dataset):
    name = "imc2021"
    position_accuracy = 0.0
    shared_focal = False

    def _root(self, scene: str) -> Path:
        return super()._root(scene) / "set_100"

    def image_names(self, scene: str) -> list[str]:
        """
        All images of a landmark, not only those of one bag.
        """
        return sorted(p.name for p in self.image_dir(scene).glob("*.jpg"))

    def units(self, scene: str) -> list[str]:
        """
        The official bags of 25 images, e.g. 'british_museum/25bag_003'. There are smaller ones too.
        """
        return sorted(f"{scene}/{p.stem}" for p in (self._root(scene) / "sub_set").glob("25bag_*.txt"))

    def load_data(self, unit: str) -> pycolmap.Reconstruction:
        """
        Ground truth of an official bag, e.g. 'british_museum/25bag_003': one camera per image, no 3D points.
        """
        landmark, bag_name = unit.split("/")
        root = self._root(landmark)
        names = sorted(Path(s).name for s in (root / "sub_set" / f"{bag_name}.txt").read_text().split())
        rec = pycolmap.Reconstruction()
        for i, name in enumerate(names, start=1):
            with h5py.File(root / "calibration" / f"calibration_{Path(name).stem}.h5") as f:
                K, R, t = f["K"][()], f["R"][()], f["T"][()].reshape(3)
            w, h = Image.open(root / "images" / name).size
            rec.add_camera_with_trivial_rig(
                pycolmap.Camera(
                    camera_id=i,
                    model="PINHOLE",
                    width=w,
                    height=h,
                    params=[K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
                )
            )
            rec.add_image_with_trivial_frame(
                pycolmap.Image(name=name, camera_id=i, image_id=i),
                pycolmap.Rigid3d(pycolmap.Rotation3d(R), t),
            )
        return rec

    def load_depth(self, scene: str, name: str) -> np.ndarray:
        """
        Multi-view stereo z-depth at the original resolution, (H, W) float32, NaN where unknown.
        """
        with h5py.File(self._root(scene) / "depth_maps" / f"{Path(name).stem}.h5") as f:
            D = f["depth"][()].astype(np.float32)
        return np.where(D > 0, D, np.nan)
