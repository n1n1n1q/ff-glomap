"""
Where data is read from and where results go.
"""

import os
from pathlib import Path


def datasets_root() -> Path:
    """
    Shared, read-only datasets: $DATASETS_ROOT, or ~/Datasets.
    """
    return Path(os.environ.get("DATASETS_ROOT", "~/Datasets")).expanduser()


def work_root() -> Path:
    """
    Outputs of this project (features, depth, runs): $FFGLOMAP_WORK, or ~/Thesis/work.
    """
    return Path(os.environ.get("FFGLOMAP_WORK", "~/Thesis/work")).expanduser()


def read_subset(dataset: str, name: str) -> list[str]:
    """
    Entries of <dataset>/subsets/<name>.txt, without comments and blank lines.
    """
    lines = (datasets_root() / dataset / "subsets" / f"{name}.txt").read_text().splitlines()
    return [s for s in (line.strip() for line in lines) if s and not s.startswith("#")]
