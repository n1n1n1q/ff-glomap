"""
The frozen dev/test split, and the guard that keeps test scenes out of development.
"""

import json
from pathlib import Path

SPLIT = json.loads((Path(__file__).parent / "split.json").read_text())


class TestSceneError(RuntimeError):
    __test__ = False  # not a pytest class


def scenes(dataset: str, part: str = "dev") -> list[str]:
    """Scene names; part is a key of split.json, e.g. dev, test, dev_gt_depth."""
    return list(SPLIT[dataset][part])


def check_allowed(dataset: str, scene: str, allow_test: bool = False) -> None:
    """Raise unless `scene` is a dev scene, or a test scene that was asked for explicitly."""
    if scene in SPLIT[dataset]["dev"]:
        return
    if scene not in SPLIT[dataset]["test"]:
        raise KeyError(f"{scene!r} is not in the {dataset} split")
    if not allow_test:
        raise TestSceneError(f"{dataset}/{scene} is a TEST scene (see PROTOCOL.md)")
