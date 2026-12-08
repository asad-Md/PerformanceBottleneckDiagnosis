# Data collection and retraining plan

This plan describes the structure this reorganization put in place and the order in which to use it. No models were retrained as part of the reorganization.

## Flow

```
scenarios/*.tsv ─► run_campaign.sh ─► data/raw/<host_id>/<run_id>/{manifest.json, sessions/*.csv}
                                              │
                         src/training/train.py (config + new version name)
                                              │
               ┌──────────────────────────────┼─────────────────────────────┐
               ▼                              ▼                             ▼
   models/<task>/<version>/        evaluations/<task>/<version>/    models/registry.json
   model, features, thresholds,    metrics.json, cv_folds.csv,       version added as "candidate"
   training_config, model_card     per_host.csv, feature_importance
                                              │
                         src/training/promote.py <task> <version>   (explicit, reversible)
                                              │
                                   src/realtime loads the new live version
```

Old versions are never modified. Rolling back means promoting the previous version again.

## Steps

1. **Restore the live v7_shap artifacts.** Run the two v7.2 notebooks, or copy existing files into the registry folders, so the current system runs from a fresh clone.
2. **Collect a balanced campaign on the laptop.** Run `run_campaign.sh --scenarios scenarios/balanced_v1.tsv --repeat 3`. Compare per-cause session counts with the legacy data.
3. **Collect on at least two more Linux machines** with different core counts and kernels (a VM is fine), using the same scenario file. `host_id` keeps them apart.
4. **Re-baseline honestly.** Train the v7.2 recipe (`configs/severity_classifier.example.json`) as a new version with session-grouped CV. Then look at `per_host.csv`, and at leave-one-host-out results once there are two or more hosts.
5. **Fix the window mismatch.** Either add per-second rate features (needs `window_s`, which the manifest provides), or add a periodic read-and-clear mode to `reader.c` so training rows are 5-second windows like realtime. Compare both as separate versions.
6. **Revisit the model config.** Retune RF size (`min_samples_leaf`, `max_depth`, `n_estimators`), re-run SHAP on the multi-host data, and decide the feature set again. Every candidate gets its own version and evaluation folder.
7. **Attribution.** Train the MLP from manifest causes, not the manual label mapping. Add an attribution task to `src/training` once the severity side is settled. The registry already supports multiple tasks.

## Conventions

- **Version names:** `v<N>` plus an optional suffix describing the change (`v9_rates`, `v9_multihost`). Never reuse a name.
- **A version is complete** when it has a model file, `feature_cols.json`, `label_thresholds.json`, `training_config.json`, `model_card.md` and `evaluations/<task>/<version>/metrics.json`.
- **Data** under `data/raw` is append-only. Re-label by changing scenario metadata in a new run, not by editing CSVs.
- **Raw campaign CSVs** are stored in Git LFS. GitHub's free LFS quota is 1 GB of storage and 1 GB of bandwidth per month, and the v7 model alone uses 396 MB of that. Prefer `.csv.gz` and keep an eye on usage.
