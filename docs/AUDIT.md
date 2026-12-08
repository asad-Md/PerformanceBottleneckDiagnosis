# Repository audit (December 2026)

This audit was done before the reorganization. It records what was found, what this reorganization changed, and what is left for the next phase.

## 1. Live pipeline (source of truth)

`src/realtime` is the live code path. It loads:

| Artifact | Before | Now |
|---|---|---|
| Severity RF (20 SHAP features) | `src/realtime/champion_model_v7_shap.pkl` (**not in git**) | `models/severity_classifier/v7_shap/model.pkl` (restored from the developer's copy, joblib-compressed 436 → 95 MB) |
| Feature list / thresholds | `src/realtime/feature_cols_v7_shap.json`, `label_thresholds_v7_shap.json` | `models/severity_classifier/v7_shap/` |
| Attribution MLP | `src/attributionAnalysis/pipeline_comparison_artifacts/baseline_original_best.pt` | `models/attribution_mlp/v7_shap/` |
| Attribution scaler | `.../feature_scaler.pkl` (**not in git on main**) | `models/attribution_mlp/v7_shap/feature_scaler.pkl` (regenerated from the notebook's data split, verified against the saved test probabilities) |

The v7.2 model and scaler were never committed, because `*.pkl` was gitignored. The model has since been supplied and added, and the scaler regenerated and verified, so both lines run from a fresh clone. The `dockerbuild` branch has *a* `feature_scaler.pkl`, but it belongs to the 33-feature attribution MLP on that branch, not the 20-feature one on main. 

Paths are now resolved through `models/registry.json` (`src/realtime/config.py`). Environment variable overrides still work, and the realtime unit tests pass (22/22).

## 2. Repository hygiene (fixed)

- **.gitignore.** There were two files: root and `eBPF_Programs/perfAnalysis12`. One entry was corrupted (`**/coverage/src/approach3/champion_model_v5.pkl`). `*.pkl` was ignored, yet 6 `.pkl` files were tracked, and `.vscode/` was ignored but tracked. Now there is a single, sectioned root `.gitignore`. Model files are ignored everywhere except `models/` and `archive/`.
- **Git LFS.** Only `src/approach3/champion_model_v7.pkl` was in LFS. Now every model extension (`*.pkl *.pt *.pth *.joblib *.onnx *.h5 *.keras *.safetensors`) is in LFS, and 10 existing model files were converted.
- **Generated files in git.** 91 libbpf/bpftool build files under `eBPF_Programs/perfAnalysis12/.output/` were untracked. Prebuilt collector binaries (`pinner`, `reader`, `*.bpf.o`) are kept deliberately, because the dashboard deployment relies on prebuilt binaries.
- **Duplicates.** `src/realtime` held byte-identical copies of the v7 metadata, including `feature_cols_v7 copy.json`; these were removed. `vmlinux.h` existed three times; the copy in `src/` was removed, and the archive keeps its own copy.
- **Notebooks.** There were 34 notebooks across 7 folders. They are now grouped under `notebooks/<stage>/` with `history/` and `experiments/` subfolders. The archived approaches keep their own notebooks.
- **Windows clone.** `git-lfs` is not installed in the main developer's Windows clone, so `champion_model_v7.pkl` always shows as modified. Run `git lfs install` there.

## 3. Branches

> **Update:** `dockerbuild` has since been merged into the `fixed` branch, with the conflicts below resolved (its 33-feature MLP is registered as `attribution_mlp/v7_full`, the backend loads models through the registry, and backup files and duplicate artifacts were removed). Two model lines now exist: `fixed-33` and `fixed-20`. The notes below record the original state.

| Branch | vs main | Last commit | Status |
|---|---|---|---|
| `dockerbuild` | +10 / −0 | 2026-10-29 | **Current.** FastAPI backend (`src/backend`), Dockerfile, deployment bundle, dashboard polish, reworked realtime collector. Not merged. |
| `feature/live-ebpf-dashboard` | +7 / −0 | 2026-10-23 | Fully contained in `dockerbuild` |
| `mlpbenchmark` | +0 / −3 | 2026-10-14 | Fully merged into main; stale |
| `phase2a-imbalance-labels`, `phase3-ordinal-classification`, `phase4-optimization` | +0 | June–July 2026 | Fully merged; stale |

No branch was merged or deleted.

**Model divergence on `dockerbuild`.** Its backend serves the full 33-feature `champion_model_v7.pkl` (396 MB) with a retrained 33-feature attribution MLP. Main's realtime code uses the 20-feature v7_shap pair. Decide which pair is canonical before merging.

**Merging `dockerbuild` after this reorganization.** Git follows the renames for unchanged files. Expect conflicts where `dockerbuild` modified files that moved here:
- `src/attributionAnalysis/pipeline_comparison_artifacts/*` (`baseline_original_best.pt`, `attribution_feature_cols.json`, `mlp_config.json`, test prediction CSVs) now live in `models/attribution_mlp/v7_shap/` and `evaluations/attribution_mlp/v7_shap/`. If the 33-feature MLP is kept, register it as a new version (for example `models/attribution_mlp/v7_full/`) instead of overwriting v7_shap.
- `src/attributionAnalysis/bottleneck_attrition_analysis_v2.ipynb` moved to `notebooks/attribution/`, and its path cells changed.
- `.gitignore` and `.gitattributes` were rewritten. Keep the new files, and add `deployment/*.tar` (already included) plus any backend-specific entries.
- `src/realtime/realtime_monitor.bpf.c` line 8 now includes `../collection/vmlinux.h` (it pointed at `../approach3/`). `dockerbuild` edits other lines of this file, so take its version and keep the new include.
- `src/realtime/*.py` and `src/frontend/*` did not move. Only `config.py`, `runtime_benchmark.py` (results directory) and `test_realtime_reader.py` changed, and `dockerbuild` does not touch those.

## 4. Findings for the next phase (not changed here)

These matter for the planned data-collection and retraining work:

1. **The training window and the inference window differ.** Each training row is one `(pid, cpu)` aggregated over a whole stress session (up to 25 minutes, written once by `reader.c`). The realtime predictor builds rows from 5-second windows. Absolute counters used as features are not normalised by window length: `ctx_switches`, `voluntary_switches`, `involuntary_switches`, `cpu_migrations`, `minor_faults`, `major_faults`, `kfree_count`, `syscall_count`, `mutex_contentions`, `rwsem_read_contentions` and `log_total_runtime_ns`. So realtime inputs are likely on a different scale from training inputs. Ratios (`*_ratio`, `runtime_per_switch`, `alloc_pressure`) and averages (`avg_*`) are window-independent. Converting counts to per-second rates, or collecting training data in the same 5-second windows, would remove this mismatch. This needs to be verified with paired data.
2. **The features mix ratios and log transforms.** Of the 20 live features, 5 are ratios, 3 are log transforms (`log1p`), 1 is a summed count (`lock_pressure`), and 11 are raw counts or averages, all fed into the same RF. `lock_pressure` is also a count that depends on window length. Trees are scale-invariant, so mixing is harmless for the RF itself. It does matter for the MLP, which is standard-scaled, and for portability across machines: raw counts scale with core count and clock speed, while ratios do not.
3. **The evaluation leaks.** `champion_model_train_v7_2.ipynb` uses a row-level `train_test_split` stratified by label. Rows from the same session end up in both train and test, so the reported F1 of 0.756 is probably optimistic. The earlier `src/ml` work used `GroupKFold` by session and saw much lower scores. `src/training` evaluates with session-grouped CV.
4. **The data comes from a single host.** All 777k training rows come from one Ryzen 7 7840HS laptop with 16 GB. Nothing in the data shows whether the model generalises to other CPUs, core counts, kernels or memory sizes. The legacy scripts also use fixed worker counts (`--cpu 128`), so the same label means different relative load on another machine. New scenarios scale with `nproc`.
5. **The labels are skewed towards CPU.** About half of the 50 session labels in `perf_metrics1.csv` are CPU or CPU-mixed workloads. This skew lines up with the SHAP ranking favouring scheduler features, and with the attribution MLP's near-zero recall on Cache (0.08) and ContextSwitch (0.03). `scenarios/balanced_v1.tsv` gives each cause a similar number of sessions.
6. **The model size comes mainly from tree settings, not feature count.** v7 is a 500-tree RF with `max_depth=20` and `min_samples_leaf=1`, trained on about 600k rows (396 MB pickled). Size grows with trees × leaves, and the leaf count is set by depth, `min_samples_leaf` and row count. Dropping from 33 to 20 features barely changes it. When the model config is revisited, raise `min_samples_leaf` (for example 20–50), cap `max_depth` or `max_leaf_nodes`, use fewer trees, or save with `joblib` compression. `src/training` records the model size for every version.
7. **The attribution labels come from session names.** Cause targets come from a hand-built label→cause mapping (`data/labels/`). Several labels are only `PARTIAL` or `WORKLOAD_DERIVED`. New campaigns declare causes per scenario in the scenario file, and the manifest carries them.
8. **The labels can't be produced by the realtime collector.** The label (`avg_stall_ns`) comes from the full collector (`src/collection/perf_monitor.bpf.c`). The reduced realtime collector does not record stall time. So training data must be collected with the full collector. If windowed training data is wanted (see 1), `reader.c` needs a periodic read-and-clear mode, as `archive/timeseries_continuous_collection/collector.c` had.
