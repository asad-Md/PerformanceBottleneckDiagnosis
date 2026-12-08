# Archive: approaches that did not work out

These folders are kept on purpose, as research evidence of what was tried, why it failed, and what it taught. Do not delete them. Nothing here is imported by live code. Each folder keeps its original files unchanged, plus a `WHY_ARCHIVED.md` note.

Notebooks and scripts in here use paths relative to their *original* location (`src/<folder>/`). They are kept as a record and are not expected to run as-is.

| Folder | Originally | Idea | Why it was dropped |
|---|---|---|---|
| [timeseries_continuous_collection](timeseries_continuous_collection/) | `src/timeSeriesApproach` | Collector that dumps every map to CSV every interval, for time-series / LSTM models | The observer effect: writing CSVs continuously became the dominant load, so every session looked the same |
| [approach2_snapshot_v1](approach2_snapshot_v1/) | `src/approach2` | First pinned-map snapshot collector (pinner + reader), session-level labels | Data sparsity and signal dilution: the session label did not describe most processes in the session |
| [early_model_trials_march29](early_model_trials_march29/) | `src/tryingModels` | First RF / PyTorch models on windowed or aggregated rows | Built on the approach2 data and session labels; superseded by per-process labels from `avg_stall_ns` |
| [multiclass_ordinal_severity_pipeline](multiclass_ordinal_severity_pipeline/) | `src/ml` | Python package: 4-class / ordinal severity, leakage-safe grouped CV, imbalance and label-strategy studies | Best grouped macro-F1 was about 0.49–0.50. Replaced by the binary high-severity classifier (v5–v7) plus separate cause attribution |
| [early_eda_plots](early_eda_plots/) | `src/plots` | Exploratory plots from the approach2 / time-series notebooks | Belong to the archived approaches above |
| [ebpf_learning_examples](ebpf_learning_examples/) | `eBPF_Programs` | eunomia-bpf / libbpf tutorial programs used while learning eBPF | Learning material, not part of the pipeline |

Superseded *versions* of the current approach (v4–v6 notebooks, unsupervised v8 and threshold experiments) are not here. They live under `notebooks/*/history` and `notebooks/*/experiments`, with their outputs under `evaluations/`.
