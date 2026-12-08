# Performance Bottleneck Diagnosis

> **Branch `fixed-20`: 20-feature model line.** The realtime pipeline uses `severity_classifier/v7_shap` + `attribution_mlp/v7_shap`. The dashboard backend still serves the 33-feature pair, because its live-reader attribution contract is built for the 33 raw metrics. Everything else matches `fixed`.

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
| Model lines | Two branches, because the final feature set waits for more varied training data: **33-feature** (`fixed`, `fixed-33`): `severity_classifier/v7` + `attribution_mlp/v7_full`. **20-feature** (`fixed-20`): `severity_classifier/v7_shap` + `attribution_mlp/v7_shap`. Both lines keep every model in `models/`; only the live versions in `models/registry.json` differ |
| Severity metrics | v7 (33): F1 (high) 0.743, PR-AUC 0.831 ([metrics](evaluations/severity_classifier/v7/champion_metrics.csv)). v7_shap (20): F1 (high) 0.756, PR-AUC 0.830 ([metrics](evaluations/severity_classifier/v7_shap/champion_metrics.csv)) |
| Attribution metrics | Both MLPs are strong on CPU and Memory and weak on Cache, IO, Lock and ContextSwitch ([v7_full](evaluations/attribution_mlp/v7_full/mlp_attribution_results.csv), [v7_shap](evaluations/attribution_mlp/v7_shap/mlp_attribution_results.csv)) |
| Dashboard | `src/backend` (FastAPI) + `src/frontend`, packaged by `Dockerfile` / `deployment/`. Serves the 33-feature pair on both lines (see `backend` in `models/registry.json`) |
| Realtime cost | ~106 ms per 5 s cycle on the test laptop ([benchmark](evaluations/runtime_benchmark/analysis/benchmark_report.md)) |
| Training data | One laptop (Ryzen 7 7840HS, 16 GB), ~780k rows from stress-ng and ML workloads |

Known limitations and the plan for the next phase are in [docs/AUDIT.md](docs/AUDIT.md) and [docs/PIPELINE_PLAN.md](docs/PIPELINE_PLAN.md).

## Repository layout

```
src/
  realtime/      live inference: reduced eBPF collector, predictor, runtime benchmark (import as src.realtime)
  backend/       FastAPI service behind the dashboard (live map reader + both models)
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
deployment/      prebuilt collector binaries + runbook for the Docker dashboard (image .tar is built, not committed)
Dockerfile       dashboard image: frontend build + backend + the backend's model versions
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

The predictor loads the live versions named in `models/registry.json` (33-feature pair on `fixed`/`fixed-33`, 20-feature pair on `fixed-20`). Set `REALTIME_SEVERITY_VERSION` / `REALTIME_ATTRIBUTION_VERSION` to any registered version to switch without editing code. Full details: [src/realtime/README.md](src/realtime/README.md). Runtime benchmark: [src/realtime/README_RUNTIME_BENCHMARK.md](src/realtime/README_RUNTIME_BENCHMARK.md).

Dashboard (Docker): see [src/backend/README.md](src/backend/README.md) and [deployment/README.md](deployment/README.md).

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

- `fixed`: candidate for `main`. The reorganized layout with `dockerbuild` (dashboard, backend, Docker) merged in and every model version registered. Live pair: 33 features. Shared fixes go here first, then into both lines below.
- `fixed-33`: the 33-feature line (currently identical to `fixed`).
- `fixed-20`: the 20-feature line (`fixed` + live versions switched to v7_shap for the realtime pipeline).
- `main`: the pre-reorganization state (Oct 14); merge `fixed` into it when ready.
- `dockerbuild`, `mlpbenchmark`, `feature/live-ebpf-dashboard`, `phase2a-imbalance-labels`, `phase3-ordinal-classification` and `phase4-optimization` are fully contained in `fixed` and hold no unique commits.
