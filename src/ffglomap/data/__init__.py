"""
Datasets as pycolmap reconstructions, in original image coordinates.

Each dataset is a class that takes the folder that holds eth3d/ and imc2021/.
"""

from ffglomap.data.dataset import Dataset, TestSceneError
from ffglomap.data.depth import depth_at
from ffglomap.data.eth3d import ETH3D
from ffglomap.data.imc2021 import IMC2021

DATASETS = {cls.name: cls for cls in (ETH3D, IMC2021)}

__all__ = ["DATASETS", "ETH3D", "IMC2021", "Dataset", "TestSceneError", "depth_at"]
