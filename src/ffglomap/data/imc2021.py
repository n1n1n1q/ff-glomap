"""
IMC2021 Phototourism test set. Poses are pseudo ground truth; each landmark has its own arbitrary scale.
"""

from pathlib import Path

import h5py
import numpy as np
import pycolmap
from PIL import Image

from ffglomap.data.split import check_allowed
from ffglomap.paths import datasets_root


def _root(landmark: str, allow_test: bool) -> Path:
    check_allowed("imc2021", landmark, allow_test)
    return datasets_root() / "imc2021" / "scenes" / landmark / "set_100"


def image_dir(landmark: str, allow_test: bool = False) -> Path:
    """
    Folder that the image names in the reconstruction are relative to.
    """
    return _root(landmark, allow_test) / "images"


def load_bag(bag: str, allow_test: bool = False) -> pycolmap.Reconstruction:
    """
    Ground truth of an official bag, e.g. 'british_museum/25bag_003': one camera per image, no 3D points.
    """
    landmark, bag_name = bag.split("/")
    root = _root(landmark, allow_test)
    names = sorted(Path(s).name for s in (root / "sub_set" / f"{bag_name}.txt").read_text().split())
    rec = pycolmap.Reconstruction()
    for i, name in enumerate(names, start=1):
        with h5py.File(root / "calibration" / f"calibration_{Path(name).stem}.h5") as f:
            K, R, t = f["K"][()], f["R"][()], f["T"][()].reshape(3)
        w, h = Image.open(root / "images" / name).size
        rec.add_camera_with_trivial_rig(
            pycolmap.Camera(
                camera_id=i, model="PINHOLE", width=w, height=h, params=[K[0, 0], K[1, 1], K[0, 2], K[1, 2]]
            )
        )
        rec.add_image_with_trivial_frame(
            pycolmap.Image(name=name, camera_id=i, image_id=i), pycolmap.Rigid3d(pycolmap.Rotation3d(R), t)
        )
    return rec


def load_depth(landmark: str, name: str, allow_test: bool = False) -> np.ndarray:
    """
    Multi-view stereo z-depth at the original resolution, (H, W) float32, NaN where unknown.
    """
    with h5py.File(_root(landmark, allow_test) / "depth_maps" / f"{Path(name).stem}.h5") as f:
        D = f["depth"][()].astype(np.float32)
    return np.where(D > 0, D, np.nan)
