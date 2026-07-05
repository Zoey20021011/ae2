# AGENTS.md

EEG attention/focus state detection research project. Processes raw EEG signals, extracts spectral features via STFT, trains convolutional autoencoders, and evaluates downstream classification.

## Project Structure

```
config.ini            # All hyperparams, paths, dataset metadata — single source of truth
ae_config.py          # Typed dataclass wrappers around config.ini
dataPreprocess.py     # Data loading, windowing, STFT, normalization
processed_data.py     # HDF5 save/load for processed datasets
model.py              # CAE model (multi-branch CNN + GRU + KAN head)
modules.py            # Reusable modules: SEBlock, TimeFreqAttention, GradientReversal
loss.py               # Loss functions: contractive, L2, orthogonal, cross-subject alignment
lr.py                 # Learning rate schedulers
train.py              # Main training script (SLOO feature extraction, train mode)
infer4feature.py      # Feature inference from trained checkpoints
scripts/              # download_data.py, prepare_processed_data.py
ML/sloo_ml.py         # Subject-LOOCV ML evaluation (SVM, KNN, RF, MLP)
M15_4_tricks.ipynb    # Exploratory notebook (original experiments, Chinese markdown)
```

## Key Commands

```bash
uv sync                                           # Install deps
uv run python train.py --mode sloo                # Train + SLOO feature extraction (default)
uv run python train.py --mode train --dataset dataset1 --ae-type CAE  # Single training run
uv run python train.py --trial                    # Trial mode (CAE only, overwrite, all datasets)
uv run python infer4feature.py --all-datasets --all-ae  # Extract latent features
uv run python ML/sloo_ml.py --all-ae              # Run downstream ML classification
uv run python scripts/download_data.py            # Download raw datasets
uv run python scripts/prepare_processed_data.py   # Prepare processed HDF5 files
uv run python -m compileall .                     # Syntax smoke check (no real linter exists)
uv build                                          # Build package (produces dist/)
```

## Gotchas

- **CUDA 12.8 required**: PyTorch uses custom index `https://download.pytorch.org/whl/cu128`. Changing Torch deps requires updating `[[tool.uv.index]]` and `[tool.uv.sources]` in `pyproject.toml`.
- **config.ini is loaded at import time** by `dataPreprocess.py`, `processed_data.py`, and `infer4feature.py`. Changing config values requires restarting processes.
- **SLOO (Subject Leave-One-Out)**: Main evaluation paradigm. Trains on all subjects except one, extracts features for held-out subject. Avoids label leakage across subjects.
- **Random seed**: `random_seed = 123457` in `config.ini`. The `set_global_seed()` function in `train.py` seeds Python, NumPy, and Torch.
- **Processed data**: HDF5 files in `data/processed/` with gzip. Arrays: `X` (windows x channels x freq x time), `y` (labels), `subjects` (subject IDs).
- **Three datasets, different formats**: Dataset 1 (EDF, 500Hz→128Hz, 19ch), Dataset 2 (MAT, 128Hz, 14ch Emotiv), Dataset 3 (TXT, STEW, 14ch).
- **No test suite**: Zero pytest tests. `thirdparty/scripts/test_lift2d.py` is a standalone smoke test, not pytest-compatible.
- **No linter/formatter**: No ruff, black, mypy, or pyright configured. Do not assume these tools are available.
- **Unused declared deps**: `hydra-core`, `datasets`, `timm`, `aim`, `soundfile`, `openpyxl`, `tensordict`, `py_vollib_vectorized`, `torch_geometric` are in `pyproject.toml` but not used in main pipeline.
- **Data/checkpoints gitignored**: `data/`, `checkpoints/` are in `.gitignore`.

## Validation Order

1. `uv run python -m compileall .` (syntax check only — no real linter)
2. `uv run pytest` (currently collects 0 tests)
3. `uv build`

## Code Conventions

- Python 3.12, managed with `uv`. Prefer `uv` over raw `pip`.
- `shell.nix` bootstraps `.venv` and sets `UV_LINK_MODE=copy` for Nix users.
- Short ML names (`X`, `y`, `subjects`) are acceptable; prefer descriptive names for reusable code.
- Add type hints to new reusable functions; annotate public args and returns.
- Seed Python, NumPy, and Torch consistently when touching training code.
- Be explicit about tensor shapes; comment shape-changing operations.
- Extract stable logic from notebook into `.py` modules when possible.
