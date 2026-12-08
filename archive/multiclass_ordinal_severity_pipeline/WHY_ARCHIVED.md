# Why archived: multi-class / ordinal severity pipeline (`src/ml`)

- **Idea.** A proper Python package (June–August 2026, phases 0–4). It cleaned data, derived a 4-class severity target from `avg_stall_ns`, removed leakage columns, and validated with `GroupKFold` by session. It studied class imbalance (SMOTE variants, class weights), label strategies (fixed thresholds vs quantiles), ordinal models, tuning and ensembles. `artifacts/current_project_state.md` and `artifacts/ordinal_summary.md` summarise the results.
- **What went wrong.** Without leakage, 4-class performance stayed low. Fixed thresholds gave macro-F1 of about 0.29–0.34. The best quantile label strategy reached about 0.50, and the ordinal models about 0.49 (MAE 0.75). The middle severity classes overlapped heavily.
- **What it led to.** The binary "high stall vs not" classifier (approach 3, v5–v7, now `models/severity_classifier/`), with causes handled by a separate attribution model.
- **Still useful.** `data/cleaning.py`, `features/selection.py` (leakage list) and `evaluation/metrics.py` are clean reference code. The grouped-CV discipline was carried into `src/training`.
