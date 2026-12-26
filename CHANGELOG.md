# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses semantic versioning.

## [1.0.0] - 2026-12-26

Final submission (Submissions 2 + 3: code and report).

### Added
- Experiment results for the core study and Extensions A, B and C (`results/`), figures, and the final report.
- `summarize` and `figures` commands, error analysis of the largest MLP errors, paired per-seed comparisons.
- End-to-end smoke test of the experiment runner (`tests/test_pipeline_smoke.py`).
- `README.md` with setup, reproduction steps and repository layout.

## [0.6.0] - Extension C: graph neural network
### Added
- Molecular graph construction (atom and bond features) and our own batching (`collate`).
- `MessagePassingLayer` and `MPNN` (sum/mean read-out, MLP head) written in plain PyTorch.
- Tests: batching equals single-graph evaluation, invariance to atom ordering, ability to overfit a tiny set.

## [0.5.0] - Extensions A and B: scaffold split, seeds, representations
### Added
- Experiment runner with resumable JSONL logging, validation-only hyper-parameter selection and a single
  test evaluation per setting.
- Bemis-Murcko scaffold split (Chemprop-style "balanced" variant, seed-dependent).
- Repetition over five seeds; RDKit descriptors and ECFP+descriptor representations.
- Command-line interface (`python -m solubility ...`).

## [0.4.0] - MLP and backpropagation
### Added
- MLP with Kaiming-normal initialisation; explicit training loop (forward, loss, backward, optimiser step)
  with early stopping on validation loss.
- Hand-derived backpropagation for a one-hidden-layer network, verified against PyTorch autograd and
  finite differences (`verify-backprop`); tiny-subset overfitting check (`overfit-check`).

## [0.3.0] - Baseline
### Added
- Random-forest baseline with a small validation-based grid search.

## [0.2.0] - Data pipeline
### Added
- SMILES validation, canonicalisation and merging of duplicate molecules (targets averaged), target summary.
- ECFP (radius 2, 2048 bits) and twelve RDKit descriptors; descriptor scaling fitted on training rows only.
- Random split and regression metrics (MAE, RMSE, R^2) with tests.

## [0.1.0] - Project scaffold
### Added
- Package layout, configuration file, pinned requirements and the raw ESOL (Delaney) dataset as distributed
  by DeepChem.
