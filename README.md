# ff-glomap

## Setup
```sh
./scripts/setup_env.sh   # needs uv; use this instead of `uv sync`, which leaves torch and pycolmap clashing on macOS
.venv/bin/pytest         # tests that need the datasets are skipped when they are missing
```

## Settings
Scripts read their settings from `conf/` with [Hydra](https://hydra.cc). Any of them can be changed on the command line:
```sh
.venv/bin/python eval/pose_auc.py dataset=eth3d scene=courtyard sparse=<folder with the models>
```
Folders of a computer (`datasets`, and `work` for everything we write) are in `conf/machine/<name>.yaml` (default `mac`).
For another computer, add a file and pass `machine=<name>`. The `ffglomap` package itself reads no settings: its loaders take the datasets folder as an argument.

## Matches
```sh
.venv/bin/python scripts/match.py dataset=eth3d 'scenes=[courtyard]'   # without `scenes`: all dev scenes
```
writes LoMa-B matches between all images to `<work>/matches/eth3d/courtyard.db`, a normal COLMAP database. IMC2021 gets one
database per landmark, which covers all its bags.
