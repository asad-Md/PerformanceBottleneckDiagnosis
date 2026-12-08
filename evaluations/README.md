# Evaluations

Saved results, one folder per model version, mirroring `models/`:

- `severity_classifier/<version>/`: metrics, confusion matrices, strategy and SHAP comparisons. `unversioned_figures/` holds approach3 plots that were never tagged with a version (they were overwritten by whichever notebook ran last). `unsupervised_v1/` and `v8_unsupervised/` hold the unsupervised experiments.
- `attribution_mlp/<version>/`: per-cause metrics, classification reports for each pipeline variant, test predictions and probabilities. `label_analysis/` holds the label→cause distribution tables.
- `threshold_calibration/`: the GMM / KDE / Otsu / change-point studies behind the 1.5 ms high-stall threshold.
- `runtime_benchmark/`: realtime overhead and latency runs (`src/realtime/runtime_benchmark.py` writes here by default) and `analysis/` with summaries, figures and `benchmark_report.md`.

New versions trained with `src/training` write `metrics.json`, `cv_folds.csv`, `per_host.csv` and `feature_importance.csv` here automatically.
