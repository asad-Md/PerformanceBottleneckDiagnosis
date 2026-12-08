# Models

Every trained model lives in `models/<task>/<version>/` and is never modified after it is written. `registry.json` lists every version and names the **live** version for each task. `src/realtime` loads the live versions, and `src/training/promote.py` changes them.

All model files are stored in **Git LFS** (`.gitattributes`). Run `git lfs install && git lfs pull` after cloning.

## severity_classifier

Binary classifier: does a `(pid, cpu)` row have high scheduling stall (`avg_stall_ns ≥ 1.5 ms`)?

| Version | Status | Contents | Notes |
|---|---|---|---|
| `v7_shap` | **live** | `feature_cols.json`, `label_thresholds.json` | v7.2 RF on 20 SHAP-selected features. **`model.pkl` missing**: re-run `notebooks/severity_classifier/champion_model_train_v7_2.ipynb` |
| `v7` | archived | `model.pkl` (396 MB), features, thresholds | Full 33-feature RF; still served by the `dockerbuild` backend |
| `v8_unsupervised` | experiment | features, thresholds | Unsupervised labelling experiment, not adopted |
| `v6`, `v5` | archived | features, thresholds | Model files were never committed |
| `pre_v5` | archived | `rf_bottleneck_classifier.pkl`, `xgb_bottleneck_classifier.pkl`, `feature_cols.json` | First approach3 models (April 2026) |

## attribution_mlp

Multi-label MLP that predicts the cause: CPU, Memory, Cache, IO, Lock, ContextSwitch.

| Version | Status | Contents | Notes |
|---|---|---|---|
| `v7_shap` | **live** | `baseline_original_best.pt` (selected), `focal_asl_only_best.pt`, `mlsmote_only_best.pt`, `hybrid_mlsmote_asl_best.pt`, feature/target lists, `mlp_config.json` | Same 20 inputs as `severity_classifier/v7_shap`. **`feature_scaler.pkl` missing**: re-run `notebooks/attribution/bottleneck_attrition_analysis_v2.ipynb` |

## Adding a version

Use `python -m src.training.train --config <config> --version <new_name>`. It writes the folder, the evaluation and a registry entry with status `candidate`. Files from older notebooks use the same layout, so they can be dropped into a new folder and registered by hand if needed.
