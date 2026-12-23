# ff-glomap

## Setup
```sh
./scripts/setup_env.sh   # needs uv; use this instead of `uv sync`, which leaves torch and pycolmap clashing on macOS
.venv/bin/pytest         # tests that need the datasets are skipped when they are missing
```

| Variable | Default | Content |
|---|---|---|
| `DATASETS_ROOT` | `~/Datasets` | shared datasets, read-only |
| `FFGLOMAP_WORK` | `~/Thesis/work` | everything this project writes |
