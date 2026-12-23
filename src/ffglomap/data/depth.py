"""
Reading values from depth maps.
"""

import numpy as np
import pycolmap


def depth_at(depth: np.ndarray, xy: np.ndarray, camera: pycolmap.Camera) -> np.ndarray:
    """
    Depth at image points, from the nearest pixel. NaN where unknown or outside the image.

    `xy` is in the camera's (original) coordinates. The map may have any resolution, as long as it covers the
    whole image.
    """
    H, W = depth.shape
    x, y = np.floor(np.asarray(xy, float) * [W / camera.width, H / camera.height]).T
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    out = np.full(len(x), np.nan)
    out[ok] = depth[y[ok].astype(int), x[ok].astype(int)]
    return out
