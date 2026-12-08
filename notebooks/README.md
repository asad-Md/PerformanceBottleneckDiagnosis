# Notebooks

Grouped by pipeline stage. Top-level notebooks in each folder belong to the current (v7) pipeline. `history/` holds earlier versions and `experiments/` holds side studies that were not adopted.

| Folder | Notebooks |
|---|---|
| `severity_classifier/` | `bottleneck_diagnosis_v7.ipynb` (model selection), `bottleneck_diagnosis_v7_2.ipynb` (SHAP feature refinement), `champion_model_train_v7.ipynb`, **`champion_model_train_v7_2.ipynb`** (writes the live model) |
| `severity_classifier/history/` | `bottleneck_diagnosis.ipynb`, `_test`, `_v4`, `_v5`, `_v6`, `bottleneck_analysis.ipynb`, `review2outputs.ipynb` |
| `severity_classifier/experiments/` | unsupervised labelling (`bottleneck_unsupervised_v1`, `bottleneck_diagnosis_v8_unsupervised`), threshold calibration (2), scheduling-delay evidence |
| `attribution/` | **`bottleneck_attrition_analysis_v2.ipynb`** (writes the live attribution MLP) |
| `attribution/history/` | `bottleneck_attribution.ipynb`, `bottleneck_attrition_analysis.ipynb`, `_balanced` |
| `realtime/` | `realtime_performance_analysis.ipynb` (runtime benchmark analysis) |

**Paths.** The bold notebooks and `realtime_performance_analysis.ipynb` locate the repository root themselves (they look for `models/registry.json`), so they run from any working directory. They read `data/legacy/laptop_omen16/` and write to `models/` and `evaluations/`.

The other notebooks are kept as a record. They use paths relative to their old folder (`src/approach3/` or `src/attributionAnalysis/`): data CSVs are now in `data/legacy/laptop_omen16/`, outputs in `evaluations/severity_classifier/`. Update those paths before re-running one.

For new model versions, prefer `src/training` over copying a notebook.
