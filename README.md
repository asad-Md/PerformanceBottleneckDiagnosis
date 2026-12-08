# Performance Bottleneck Diagnosis

AI-assisted, per-process performance bottleneck diagnosis for multicore Linux systems.

An eBPF collector counts scheduler, memory, syscall and lock events per `(pid, cpu)` inside the kernel. A userspace pipeline turns those counters into features. Two models then run on every polling window:

1. **Severity classifier** (Random Forest): is this process suffering a high scheduling stall? (`avg_stall_ns ≥ 1.5 ms`)
2. **Cause attribution** (multi-label MLP): which resources are responsible? (CPU, Memory, Cache, IO, Lock, ContextSwitch)

```
stress-test sessions ──► src/collection ──► data/ ──► src/training ──► models/<task>/<version>/
                                                         │                     │
                                                         ▼                     ▼ (live version, models/registry.json)
                                                   evaluations/        src/realtime ──► dashboard (src/frontend)
```

## Current state

| | |
|---|---|
| Live severity model | `severity_classifier/v7_shap`: RF, 500 trees, 20 SHAP-selected features. Held-out F1 (high) 0.756, PR-AUC 0.830 ([metrics](evaluations/severity_classifier/v7_shap/champion_metrics.csv)) |
| Live attribution model | `attribution_mlp/v7_shap`: MLP 20→64→24→16→6. Strong on CPU/Memory, weak recall on Cache, IO, Lock and ContextSwitch ([metrics](evaluations/attribution_mlp/v7_shap/mlp_attribution_results.csv)) |
| Realtime cost | ~106 ms per 5 s cycle on the test laptop ([benchmark](evaluations/runtime_benchmark/analysis/benchmark_report.md)) |
| Training data | One laptop (Ryzen 7 7840HS, 16 GB), ~780k rows from stress-ng and ML workloads |

> **Missing live artifact.** `models/attribution_mlp/v7_shap/feature_scaler.pkl` was never committed. Run `notebooks/attribution/bottleneck_attrition_analysis_v2.ipynb` (see [Realtime pipeline](#realtime-pipeline)) or copy the file into that folder before running the predictor.

Known limitations and the plan for the next phase are in [docs/AUDIT.md](docs/AUDIT.md) and [docs/PIPELINE_PLAN.md](docs/PIPELINE_PLAN.md).

## Repository layout

```
src/
  realtime/      live inference: reduced eBPF collector, predictor, runtime benchmark (import as src.realtime)
  frontend/      React/Vite dashboard
  collection/    training-data collector (perf_monitor.bpf.c, pinner, reader), stress scenarios, campaign runner
  training/      retraining pipeline: new versioned models + evaluations, model registry tools
models/
  registry.json  which version of each model is live; every version is kept
  severity_classifier/<version>/   model.pkl, feature_cols.json, label_thresholds.json
  attribution_mlp/<version>/       *.pt, scaler, feature and target lists
evaluations/     metrics, plots and benchmark results, one folder per model version
data/
  legacy/        datasets collected before this layout (laptop only)
  raw/           new campaigns: <host_id>/<run_id>/manifest.json + sessions/*.csv
  labels/        session-label → cause mappings for the legacy data
notebooks/       grouped by stage: severity_classifier/, attribution/, realtime/ (history/ and experiments/ inside)
docs/            architecture diagrams, report drafts, research notes, audit
archive/         earlier approaches that did not work out, kept as research evidence (see archive/README.md)
```

Each top-level folder has a README that explains its conventions.

## Setup

```bash
# Git LFS is required: every model file (*.pkl, *.pt, ...) is stored in LFS.
git lfs install          # once per machine (Git for Windows: included; Ubuntu: sudo apt install git-lfs)
git clone https://github.com/asad-Md/PerformanceBottleneckDiagnosis.git
cd PerformanceBottleneckDiagnosis
git lfs pull             # downloads the models (the v7 full model alone is ~400 MB)

python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

The eBPF parts need Linux with BTF, `clang` (BPF target), `gcc`, libbpf, libelf, zlib and `bpftool`, and must run as root.

## Realtime pipeline

```bash
# 1. Build and start the reduced collector (terminal 1)
cd src/realtime
clang -O2 -g -target bpf -D__TARGET_ARCH_x86 -I/usr/include/bpf -c realtime_monitor.bpf.c -o realtime_monitor.bpf.o
gcc -O2 -Wall -Wextra -o realtime_pinner pinner.c -lbpf -lelf -lz
sudo ./realtime_pinner --obj ./realtime_monitor.bpf.o

# 2. Run diagnosis from the repository root (terminal 2)
sudo -E "$(which python)" -m src.realtime.predictor
```

The predictor loads the live versions named in `models/registry.json`. Set `REALTIME_SEVERITY_VERSION=v7` (or any other registered version) to try a different model without editing code. Full details: [src/realtime/README.md](src/realtime/README.md). Runtime benchmark: [src/realtime/README_RUNTIME_BENCHMARK.md](src/realtime/README_RUNTIME_BENCHMARK.md).

To recreate the missing attribution scaler, run `notebooks/attribution/bottleneck_attrition_analysis_v2.ipynb`. It finds the repository root on its own and writes straight into `models/` and `evaluations/` (it overwrites the v7_shap MLP files with a fresh training run, so commit or compare the result deliberately).

## Collecting new data

```bash
cd src/collection
# build once: see src/collection/README.md
sudo -v
./run_campaign.sh --scenarios scenarios/balanced_v1.tsv --repeat 2
```

Each campaign writes `data/raw/<host_id>/<run_id>/` with one CSV per session and a `manifest.json` that records the host (CPU, cores, RAM, kernel), collector checksums and each session's intended causes. Run the same scenario file on different machines to build a multi-host dataset. See [src/collection/README.md](src/collection/README.md).

## Retraining

```bash
cp src/training/configs/severity_classifier.example.json my_config.json   # edit data, features, model params
python -m src.training.train --config my_config.json --version v9
python -m src.training.promote severity_classifier v9                     # only when v9 should go live
```

Training refuses to overwrite an existing version. It evaluates with session-grouped cross-validation and reports metrics per host. It registers the result as a *candidate* without touching the live model. See [src/training/README.md](src/training/README.md).

## Branches

- `main`: this layout and the v7.2 realtime pipeline.
- `dockerbuild`: newest work (Oct 2026). Adds a FastAPI backend, the Docker image and the dashboard deployment bundle. Not merged yet. Its backend still serves the full 33-feature v7 model. See [docs/AUDIT.md](docs/AUDIT.md#branches) for merge notes.
- `mlpbenchmark`, `feature/live-ebpf-dashboard`, `phase2a-imbalance-labels`, `phase3-ordinal-classification` and `phase4-optimization` are fully merged into `main` or `dockerbuild` and hold no unique commits.
