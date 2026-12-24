"""
Abstract dataset class
"""

import json
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pycolmap


class TestSceneError(RuntimeError):
    __test__ = False  # not a pytest class


class Dataset(ABC):
    """
    Abstract dataset loader class
    """

    name: str
    position_accuracy: float
    shared_focal: bool  # whether all images of a scene were taken with one focal length
    _splits = json.loads((Path(__file__).parent / "split.json").read_text())

    def __init__(self, path: Path, allow_test: bool = False) -> None:
        self._path = path
        self._allow_test = allow_test

    def scenes(self, part: str = "dev") -> list[str]:
        """
        Scene names; part is a key of split.json, e.g. dev, test, dev_gt_depth.
        """
        return list(self._splits[self.name][part])

    def check_allowed(self, scene: str) -> None:
        """
        Raise unless `scene` is a dev scene, or a test scene that was asked for explicitly.
        """
        if scene in self._splits[self.name]["dev"]:
            return
        if scene not in self._splits[self.name]["test"]:
            raise KeyError(f"{scene!r} is not in the {self.name} split")
        if not self._allow_test:
            raise TestSceneError(f"{self.name}/{scene} is a TEST scene (see PROTOCOL.md)")

    def _root(self, scene: str) -> Path:
        """
        Folder of a scene. Raises for a test scene that was not asked for.
        """
        self.check_allowed(scene)
        return Path(self._path) / self.name / "scenes" / scene

    def image_dir(self, scene: str) -> Path:
        """
        Folder that the image names are relative to.
        """
        return self._root(scene) / "images"

    @abstractmethod
    def image_names(self, scene: str) -> list[str]:
        pass

    @abstractmethod
    def load_depth(self, scene: str, name: str) -> np.ndarray:
        pass

    @abstractmethod
    def units(self, scene: str) -> list[str]:
        """
        The image sets of a scene that are reconstructed and scored on their own.
        """

    @abstractmethod
    def load_data(self, unit: str) -> pycolmap.Reconstruction:
        """
        Ground truth of one of the `units` of a scene.
        """
