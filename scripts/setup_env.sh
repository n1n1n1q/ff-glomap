#!/bin/sh
# Create or update .venv. Run this instead of a bare `uv sync`.
# Compiling PoseLib needs a C++ compiler and Eigen 3 (Ubuntu: libeigen3-dev, macOS: brew install eigen).
set -eu
cd "$(dirname "$0")/.."
uv sync --extra priors

# macOS only: torch and pycolmap each bundle libomp, and loading both aborts the process.
# Make pycolmap use torch's copy. (KMP_DUPLICATE_LIB_OK=TRUE would hide the abort but can corrupt results.)
if [ "$(uname)" = Darwin ]; then
    site=$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
    test -f "$site/torch/lib/libomp.dylib"
    test -e "$site/pycolmap/.dylibs/libomp.dylib"
    ln -sf ../../torch/lib/libomp.dylib "$site/pycolmap/.dylibs/libomp.dylib"
fi
.venv/bin/python -c "import torch, pycolmap, poselib, loma, moge.model.v2; print('environment OK: torch', torch.__version__, '| pycolmap', pycolmap.__version__)"
.venv/bin/pre-commit install  # checks run on every git commit
