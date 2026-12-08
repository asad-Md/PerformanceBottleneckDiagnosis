# Retraining pipeline

`src/training` builds new model versions from `data/` without touching existing ones.

```bash
python -m src.training.train --config src/training/configs/severity_classifier.example.json --version v9
python -m src.training.promote severity_classifier v9      # make it live (reversible: promote the old one again)
python -m pytest src/training                              # pipeline tests on synthetic data
```

## What `train` does

1. Loads every run matching `data.raw_runs` (via `manifest.json`) and the listed `data.legacy_csvs`, tagging each row with `host_id`, `run_id` and `session_id`.
2. Applies the v7.2 row filter and builds features with `src.realtime.realtime_reader.engineer_features_v5`. This is the same function the predictor uses, so training and inference features cannot drift apart.
3. Labels rows as high-stall (`avg_stall_ns ≥ label.high_threshold_ns`).
4. Evaluates with `GroupKFold` by session (no session in both train and test), reports per host, and tunes the decision threshold on out-of-fold predictions if `evaluation.decision_threshold` is `"tune"`.
5. Fits the final model on all data and writes:
   - `models/<task>/<version>/`: `model.pkl` (joblib, compressed), `feature_cols.json`, `label_thresholds.json`, `training_config.json`, `model_card.md`
   - `evaluations/<task>/<version>/`: `metrics.json` (including model size), `cv_folds.csv`, `per_host.csv`, `feature_importance.csv`
6. Adds the version to `models/registry.json` with status `candidate`.

It refuses to run if the version folder or registry entry already exists.

## Config

See `configs/severity_classifier.example.json`, which reproduces the v7.2 recipe. The key fields:
- `features`: ordered list; it must exist after feature engineering.
- `model.type`: currently `random_forest`. Add entries to `MODEL_TYPES` in `train.py` for others.
- `model.params`: passed straight to the estimator.

## Not done yet

- An attribution MLP task (the registry and data loader already carry the cause columns).
- Rate (per-second) features and leave-one-host-out evaluation. See `docs/PIPELINE_PLAN.md`.
