# Models

Every trained model lives in `models/<task>/<version>/` and is never modified after it is written. `registry.json` lists every version and names the **live** version for each task, which `src/realtime` loads and `src/training/promote.py` changes. Its `backend` entry names the versions the dashboard backend serves. The `fixed-33` and `fixed-20` branches differ only in these live entries.

All model files are stored in **Git LFS** (`.gitattributes`). Run `git lfs install && git lfs pull` after cloning.

## severity_classifier

Binary classifier: does a `(pid, cpu)` row have high scheduling stall (`avg_stall_ns ≥ 1.5 ms`)?

| Version | Status | Contents | Notes |
|---|---|---|---|
| `v7` | live on the 33-feature line | `model.pkl` (396 MB), features, thresholds | Full 33-feature RF; also served by the dashboard backend |
| `v7_shap` | live on the 20-feature line | `model.pkl` (95 MB, joblib-compressed), `feature_cols.json`, `label_thresholds.json` | v7.2 RF on 20 SHAP-selected features (500 trees, depth 20) |
| `v8_unsupervised` | experiment | features, thresholds | Unsupervised labelling experiment, not adopted |
| `v6`, `v5` | archived | features, thresholds | Model files were never committed |
| `pre_v5` | archived | `rf_bottleneck_classifier.pkl`, `xgb_bottleneck_classifier.pkl`, `feature_cols.json` | First approach3 models (April 2026) |

## attribution_mlp

Multi-label MLP that predicts the cause: CPU, Memory, Cache, IO, Lock, ContextSwitch.

| Version | Status | Contents | Notes |
|---|---|---|---|
| `v7_full` | live on the 33-feature line | `baseline_original_best.pt`, `feature_scaler.pkl`, feature/target lists, `mlp_config.json` | 33 inputs (from the `dockerbuild` branch); also served by the dashboard backend |
| `v7_shap` | live on the 20-feature line | `baseline_original_best.pt` (selected), `focal_asl_only_best.pt`, `mlsmote_only_best.pt`, `hybrid_mlsmote_asl_best.pt`, `feature_scaler.pkl`, feature/target lists, `mlp_config.json` | Same 20 inputs as `severity_classifier/v7_shap`. The scaler was regenerated from the notebook's data split and verified against the saved test probabilities (max diff 5e-6) |

## Adding a version

Use `python -m src.training.train --config <config> --version <new_name>`. It writes the folder, the evaluation and a registry entry with status `candidate`. Files from older notebooks use the same layout, so they can be dropped into a new folder and registered by hand if needed.
